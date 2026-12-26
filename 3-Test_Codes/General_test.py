"""
General_test.py
---------------
Tüm modelleri test eder ve karşılaştırır.

Kullanım:
    python General_test.py --model efficientnet
    python General_test.py --model resnet34
    python General_test.py --model mobilenet
    python General_test.py --compare
"""

import cv2
import numpy as np
import torch
import argparse
from pathlib import Path
from tqdm import tqdm

import torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision import models

# ================= CONFIG =================
DATASET_ROOT = Path("/home/argeyz/Desktop/Broken_ID/Data")
MODEL_BASE   = Path("/home/argeyz/Desktop/Broken_ID/1-Models")
OUTPUT_DIR   = Path("/home/argeyz/Desktop/Broken_ID/Test_Results")

IMG_SIZE     = 320
THRESHOLD    = 0.5
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_CONFIG = {
    "efficientnet": {
        "class":   "EfficientUNet",
        "weights": MODEL_BASE / "model_efficientnet" / "efficientunet_best.pth",
    },
    "resnet34": {
        "class":   "VanillaUNet",
        "weights": MODEL_BASE / "model_resnet34" / "resnet34_best.pth",
    },
    "mobilenet": {
        "class":   "VanillaUNet",
        "weights": MODEL_BASE / "model_mobilenet" / "mobilenet_best.pth",
    },
}
# ==========================================


# ─────────────────────────────────────────
# Ortak bloklar
# ─────────────────────────────────────────

class ConvBnRelu(nn.Module):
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


# ─────────────────────────────────────────
# Vanilla U-Net (resnet34 ve mobilenet için)
# downs: [64,128,256,512], bottleneck:1024, ups mirror
# ─────────────────────────────────────────

class VanillaUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups   = nn.ModuleList()
        self.pool  = nn.MaxPool2d(2, 2)

        # Encoder
        for feat in features:
            self.downs.append(ConvBnRelu(in_channels, feat))
            in_channels = feat

        # Bottleneck
        self.bottleneck = ConvBnRelu(features[-1], features[-1] * 2)

        # Decoder
        for feat in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feat * 2, feat, 2, 2))
            self.ups.append(ConvBnRelu(feat * 2, feat))

        self.final = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skip_connections = []
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x)
            skip = skip_connections[i // 2]
            if x.shape != skip.shape:
                x = TF.resize(x, size=skip.shape[2:])
            x = torch.cat([x, skip], dim=1)
            x = self.ups[i + 1](x)

        return self.final(x)


# ─────────────────────────────────────────
# EfficientNet-B4 U-Net
# ─────────────────────────────────────────

class EfficientDecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_ch, in_ch, 2, 2)
        self.conv     = ConvBnRelu(in_ch + skip_ch, out_ch)

    def forward(self, x, skip=None):
        x = self.upsample(x)
        if skip is not None:
            if x.shape[2:] != skip.shape[2:]:
                x = TF.resize(x, size=skip.shape[2:])
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class EfficientUNet(nn.Module):
    def __init__(self, out_channels=1, pretrained=False):
        super().__init__()
        weights  = models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b4(weights=weights).features

        self.enc0 = backbone[0]
        self.enc1 = backbone[1]
        self.enc2 = backbone[2]
        self.enc3 = backbone[3]
        self.enc4 = nn.Sequential(backbone[4], backbone[5])
        self.enc5 = nn.Sequential(backbone[6], backbone[7], backbone[8])

        self.dec5 = EfficientDecoderBlock(1792, 160, 256)
        self.dec4 = EfficientDecoderBlock(256,   56, 128)
        self.dec3 = EfficientDecoderBlock(128,   32,  64)
        self.dec2 = EfficientDecoderBlock(64,    24,  32)
        self.dec1 = EfficientDecoderBlock(32,    48,  16)
        self.dec0 = EfficientDecoderBlock(16,     0,  16)

        self.final = nn.Conv2d(16, out_channels, 1)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)

        d = self.dec5(e5, e4)
        d = self.dec4(d,  e3)
        d = self.dec3(d,  e2)
        d = self.dec2(d,  e1)
        d = self.dec1(d,  e0)
        d = self.dec0(d)

        if d.shape[2:] != x.shape[2:]:
            d = TF.resize(d, size=x.shape[2:])
        return self.final(d)


# ─────────────────────────────────────────
# Model yükleme
# ─────────────────────────────────────────

def load_model(model_name: str):
    cfg = MODEL_CONFIG[model_name]

    if cfg["class"] == "EfficientUNet":
        model = EfficientUNet(pretrained=False).to(DEVICE)
    else:
        model = VanillaUNet().to(DEVICE)

    state_dict = torch.load(cfg["weights"], map_location=DEVICE, weights_only=False)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"✅ {model_name} yüklendi: {cfg['weights']}")
    return model


# ─────────────────────────────────────────
# Yardımcı fonksiyonlar
# ─────────────────────────────────────────

def preprocess(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_r   = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    t       = torch.from_numpy(img_r.transpose(2, 0, 1)).float() / 255.0
    mean    = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std     = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((t - mean) / std).unsqueeze(0)


def compute_metrics(pred_bin, gt_bin):
    p  = pred_bin.flatten().astype(np.float32)
    g  = gt_bin.flatten().astype(np.float32)
    tp = np.sum((p == 1) & (g == 1))
    fp = np.sum((p == 1) & (g == 0))
    fn = np.sum((p == 0) & (g == 1))
    iou       = tp / (tp + fp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)
    recall    = tp / (tp + fn + 1e-6)
    f1        = 2 * precision * recall / (precision + recall + 1e-6)
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1}


def make_overlay(img_bgr, pred_mask, gt_mask=None):
    h, w = img_bgr.shape[:2]
    pred = cv2.resize(pred_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    out  = img_bgr.copy()
    if gt_mask is not None:
        gt = cv2.resize(gt_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        out[gt == 1] = (out[gt == 1] * 0.5 + np.array([0, 200, 0]) * 0.5).astype(np.uint8)
        out[(pred == 1) & (gt == 1)] = (out[(pred == 1) & (gt == 1)] * 0.5 + np.array([0, 200, 200]) * 0.5).astype(np.uint8)
        out[(pred == 1) & (gt == 0)] = (out[(pred == 1) & (gt == 0)] * 0.5 + np.array([0, 0, 220]) * 0.5).astype(np.uint8)
    else:
        out[pred == 1] = (out[pred == 1] * 0.5 + np.array([0, 0, 220]) * 0.5).astype(np.uint8)
    return out


def put_text(img, lines, start_y=25, color=(255, 255, 255)):
    for i, line in enumerate(lines):
        y = start_y + i * 28
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
        cv2.putText(img, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return img


# ─────────────────────────────────────────
# Test fonksiyonu
# ─────────────────────────────────────────

def test_model(model_name: str, save_visuals=True):
    print(f"\n{'='*50}")
    print(f"Test: {model_name.upper()}")
    print(f"{'='*50}")

    model   = load_model(model_name)
    out_dir = OUTPUT_DIR / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = {"iou": [], "precision": [], "recall": [], "f1": []}
    class_iou   = {"broken": [], "not_broken": []}

    for split in ["broken", "not_broken"]:
        img_dir   = DATASET_ROOT / split / "images"
        mask_dir  = DATASET_ROOT / split / "masks"
        split_out = out_dir / split
        split_out.mkdir(parents=True, exist_ok=True)

        if not img_dir.exists():
            print(f"⚠️  {img_dir} bulunamadı, atlanıyor.")
            continue

        # .jpg, .jpeg, .png hepsini tara
        files = list(img_dir.glob("*.jpg")) + \
                list(img_dir.glob("*.jpeg")) + \
                list(img_dir.glob("*.png"))
        print(f"\n{split}: {len(files)} görsel")

        for img_path in tqdm(files):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue

            # GT mask (varsa)
            gt_mask = None
            if mask_dir.exists():
                mask_p = mask_dir / (img_path.stem + ".png")
                if mask_p.exists():
                    m       = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
                    gt_mask = (m > 127).astype(np.uint8)

            # Tahmin
            with torch.no_grad():
                inp  = preprocess(img_bgr).to(DEVICE)
                prob = torch.sigmoid(model(inp)).squeeze().cpu().numpy()
            pred_mask = (prob > THRESHOLD).astype(np.uint8)

            crack_ratio = pred_mask.sum() / pred_mask.size
            is_broken   = crack_ratio > 0.0001
            status      = "KIRIK" if is_broken else "SAGLAM"
            color       = (0, 0, 255) if is_broken else (0, 200, 0)

            # Metrikler
            if gt_mask is not None:
                gt_r = cv2.resize(gt_mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
                m    = compute_metrics(pred_mask, gt_r)
                for k in all_metrics:
                    all_metrics[k].append(m[k])
                class_iou[split].append(m["iou"])

            # Görsel kaydet
            if save_visuals:
                h, w       = img_bgr.shape[:2]
                overlay    = make_overlay(img_bgr, pred_mask, gt_mask)
                prob_vis   = cv2.resize((prob * 255).astype(np.uint8), (w, h))
                prob_color = cv2.applyColorMap(prob_vis, cv2.COLORMAP_JET)

                put_text(overlay, [f"{status}", f"crack: {crack_ratio*100:.2f}%"], color=color)
                cv2.putText(prob_color, "Heatmap", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                combined = np.hstack([img_bgr, prob_color, overlay])
                # Çıktı her zaman .jpg olarak kaydet
                out_name = img_path.stem + ".jpg"
                cv2.imwrite(str(split_out / out_name), combined)

    # Özet
    print(f"\n{'─'*40}")
    print(f"{'Model':<15}: {model_name.upper()}")
    if all_metrics["iou"]:
        print(f"{'IoU':<15}: {np.mean(all_metrics['iou']):.4f}")
        print(f"{'Precision':<15}: {np.mean(all_metrics['precision']):.4f}")
        print(f"{'Recall':<15}: {np.mean(all_metrics['recall']):.4f}")
        print(f"{'F1':<15}: {np.mean(all_metrics['f1']):.4f}")
        if class_iou["broken"]:
            print(f"{'Broken IoU':<15}: {np.mean(class_iou['broken']):.4f}")
        if class_iou["not_broken"]:
            print(f"{'NotBroken IoU':<15}: {np.mean(class_iou['not_broken']):.4f}")
    else:
        print("Metrik hesaplanamadı (mask bulunamadı veya görsel yok).")
    print(f"{'─'*40}")

    return {
        "model":     model_name,
        "iou":       np.mean(all_metrics["iou"])       if all_metrics["iou"] else 0,
        "precision": np.mean(all_metrics["precision"]) if all_metrics["precision"] else 0,
        "recall":    np.mean(all_metrics["recall"])    if all_metrics["recall"] else 0,
        "f1":        np.mean(all_metrics["f1"])        if all_metrics["f1"] else 0,
    }


def compare_all():
    results = []
    for model_name, cfg in MODEL_CONFIG.items():
        if not cfg["weights"].exists():
            print(f"⚠️  {model_name} ağırlığı bulunamadı, atlanıyor: {cfg['weights']}")
            continue
        r = test_model(model_name, save_visuals=True)
        results.append(r)

    if not results:
        print("Hiç model bulunamadı!")
        return

    print(f"\n{'='*60}")
    print("MODEL KARŞILAŞTIRMASI")
    print(f"{'='*60}")
    print(f"{'Model':<16} {'IoU':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print(f"{'─'*60}")
    for r in sorted(results, key=lambda x: x["iou"], reverse=True):
        print(f"{r['model']:<16} {r['iou']:>8.4f} {r['precision']:>10.4f} "
              f"{r['recall']:>8.4f} {r['f1']:>8.4f}")
    print(f"{'='*60}")
    winner = max(results, key=lambda x: x["iou"])
    print(f"🏆 En iyi model: {winner['model'].upper()} (IoU: {winner['iou']:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   type=str, choices=["efficientnet", "resnet34", "mobilenet"])
    parser.add_argument("--compare", action="store_true", help="Tüm modelleri karşılaştır")
    args = parser.parse_args()

    if args.compare:
        compare_all()
    elif args.model:
        test_model(args.model)
    else:
        parser.print_help()