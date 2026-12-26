import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from pathlib import Path
from tqdm import tqdm

# ================= CONFIG =================
MODEL_PATH   = Path("/home/argeyz/Desktop/Broken_ID/1-Models/Model_UNet/unet_best.pth")
TEST_DIR     = Path("//home/argeyz/Desktop/Broken_ID/Data")  # veya ayrı test klasörü
OUTPUT_DIR   = Path("/home/argeyz/Desktop/Broken_ID/Test_Results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE     = 320
THRESHOLD    = 0.5
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
# ==========================================


# ========== U-NET (train.py ile aynı) ==========

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super().__init__()
        self.downs      = nn.ModuleList()
        self.ups        = nn.ModuleList()
        self.pool       = nn.MaxPool2d(2, 2)

        ch = in_channels
        for f in features:
            self.downs.append(DoubleConv(ch, f))
            ch = f

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(f * 2, f, 2, 2))
            self.ups.append(DoubleConv(f * 2, f))

        self.final = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for i in range(0, len(self.ups), 2):
            x    = self.ups[i](x)
            skip = skips[i // 2]
            if x.shape != skip.shape:
                x = TF.resize(x, size=skip.shape[2:])
            x = torch.cat([skip, x], dim=1)
            x = self.ups[i + 1](x)

        return self.final(x)


# ========== YARDIMCI FONKSİYONLAR ==========

def preprocess(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    t = torch.from_numpy(img_resized.transpose(2, 0, 1)).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    t = (t - mean) / std
    return t.unsqueeze(0)


def compute_metrics(pred_bin, mask_bin):
    """IoU, Precision, Recall, F1 hesaplar."""
    pred = pred_bin.flatten()
    gt   = mask_bin.flatten()

    tp = np.sum((pred == 1) & (gt == 1))
    fp = np.sum((pred == 1) & (gt == 0))
    fn = np.sum((pred == 0) & (gt == 1))
    tn = np.sum((pred == 0) & (gt == 0))

    iou       = tp / (tp + fp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall    = tp / (tp + fn + 1e-6)
    f1        = 2 * precision * recall / (precision + recall + 1e-6)

    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1}


def overlay_mask(img_bgr, pred_mask, gt_mask=None):
    """
    Tahmin maskesini görsel üzerine bindirir.
    - Kırmızı: model kırık tespit etti
    - Yeşil: gerçek kırık bölge (gt varsa)
    - Sarı: ikisi de kırık (overlap)
    """
    h, w = img_bgr.shape[:2]
    pred_resized = cv2.resize(pred_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    overlay = img_bgr.copy()

    if gt_mask is not None:
        gt_resized = cv2.resize(gt_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        # Yeşil: sadece GT
        overlay[gt_resized == 1] = (overlay[gt_resized == 1] * 0.5 + np.array([0, 200, 0]) * 0.5).astype(np.uint8)
        # Sarı: overlap
        overlap = (pred_resized == 1) & (gt_resized == 1)
        overlay[overlap] = (overlay[overlap] * 0.5 + np.array([0, 200, 200]) * 0.5).astype(np.uint8)
        # Kırmızı: sadece pred
        only_pred = (pred_resized == 1) & (gt_resized == 0)
        overlay[only_pred] = (overlay[only_pred] * 0.5 + np.array([0, 0, 220]) * 0.5).astype(np.uint8)
    else:
        overlay[pred_resized == 1] = (overlay[pred_resized == 1] * 0.5 + np.array([0, 0, 220]) * 0.5).astype(np.uint8)

    return overlay


def add_label(img, text, color=(255, 255, 255)):
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3)
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return img


# ========== ANA TEST ==========

def run_test():
    print(f"Cihaz: {DEVICE}")
    print(f"Model yükleniyor: {MODEL_PATH}")

    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print("Model yüklendi!\n")

    all_metrics = {"iou": [], "precision": [], "recall": [], "f1": []}
    results_by_class = {"broken": [], "not_broken": []}

    for split in ["broken", "not_broken"]:
        img_dir  = TEST_DIR / split / "images"
        mask_dir = TEST_DIR / split / "masks"
        out_dir  = OUTPUT_DIR / split
        out_dir.mkdir(parents=True, exist_ok=True)

        if not img_dir.exists():
            continue

        files = list(img_dir.glob("*.jpg"))
        print(f"{split} test ediliyor ({len(files)} görsel)...")

        for img_path in tqdm(files):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue

            # Maske yükle
            mask_path = mask_dir / (img_path.stem + ".png")
            gt_mask = None
            if mask_path.exists():
                m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                gt_mask = (m > 127).astype(np.uint8)

            # Tahmin
            with torch.no_grad():
                inp  = preprocess(img_bgr).to(DEVICE)
                pred = model(inp)
                prob = torch.sigmoid(pred).squeeze().cpu().numpy()

            pred_mask = (prob > THRESHOLD).astype(np.uint8)

            # Kırık mı değil mi kararı
            crack_ratio = pred_mask.sum() / pred_mask.size
            is_broken   = crack_ratio > 0.001  # piksel oranı eşiği

            # Metrikler
            if gt_mask is not None:
                m = compute_metrics(pred_mask, cv2.resize(gt_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST))
                for k in all_metrics:
                    all_metrics[k].append(m[k])
                results_by_class[split].append(m["iou"])

            # Görsel kaydet
            overlay = overlay_mask(img_bgr, pred_mask, gt_mask)
            status  = "KIRIK" if is_broken else "SAĞLAM"
            color   = (0, 0, 255) if is_broken else (0, 200, 0)
            add_label(overlay, f"{status} | crack: {crack_ratio*100:.2f}%", color)

            # Yan yana görsel oluştur
            h, w = img_bgr.shape[:2]
            prob_vis  = (prob * 255).astype(np.uint8)
            prob_color = cv2.applyColorMap(prob_vis, cv2.COLORMAP_JET)
            prob_resized = cv2.resize(prob_color, (w, h))

            combined = np.hstack([img_bgr, prob_resized, overlay])
            cv2.imwrite(str(out_dir / img_path.name), combined)

    # Özet
    print("\n" + "="*50)
    print("TEST SONUÇLARI")
    print("="*50)
    if all_metrics["iou"]:
        print(f"Ortalama IoU:       {np.mean(all_metrics['iou']):.4f}")
        print(f"Ortalama Precision: {np.mean(all_metrics['precision']):.4f}")
        print(f"Ortalama Recall:    {np.mean(all_metrics['recall']):.4f}")
        print(f"Ortalama F1:        {np.mean(all_metrics['f1']):.4f}")
        print(f"\nBroken IoU:     {np.mean(results_by_class['broken']):.4f}")
        print(f"Not_broken IoU: {np.mean(results_by_class['not_broken']):.4f}")
    print(f"\nSonuçlar kaydedildi: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_test()