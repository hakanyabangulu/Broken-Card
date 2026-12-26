import os
import cv2
import numpy as np
import random
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from torchvision import models

# ================= CONFIG =================
DATASET_ROOT = Path("/home/argeyz/Desktop/Broken_ID/0-Augmentation/augmented_dataset_v2")
OUTPUT_DIR   = Path("/home/argeyz/Desktop/Broken_ID/1-Models/model_efficientnet_dif")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE     = 320
BATCH_SIZE   = 4
NUM_EPOCHS   = 80
LR           = 5e-5       # EfficientNet için daha düşük LR
VAL_SPLIT    = 0.2
NUM_WORKERS  = 2
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(42)
torch.manual_seed(42)
# ==========================================


# ========== DATASET ==========

class IDCardDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        img  = cv2.imread(str(img_path))
        img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        img  = cv2.resize(img,  (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        mask = (mask > 127).astype(np.float32)

        img_t  = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()

        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_t = (img_t - mean) / std

        return img_t, mask_t


def load_samples():
    samples = []
    for split in ["broken", "not_broken"]:
        img_dir  = DATASET_ROOT / split / "images"
        mask_dir = DATASET_ROOT / split / "masks"
        if not img_dir.exists():
            continue
        for img_file in img_dir.glob("*.jpg"):
            mask_file = mask_dir / (img_file.stem + ".png")
            if mask_file.exists():
                samples.append((img_file, mask_file))
    random.shuffle(samples)
    print(f"Toplam örnek: {len(samples)}")
    return samples


# ========== EFFICIENTNet + U-NET ==========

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


class DecoderBlock(nn.Module):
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
    """
    EfficientNet-B4 encoder + U-Net decoder
    EfficientNet-B4 kanal boyutları:
      stem  : 48
      block1: 24
      block2: 32
      block3: 56
      block4: 112
      block5: 160
      block6: 272
      top   : 1792
    """
    def __init__(self, out_channels=1, pretrained=True):
        super().__init__()

        weights = models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b4(weights=weights)
        features = backbone.features  # 9 blok (0-8)

        # Encoder katmanları — skip connection noktaları
        self.enc0 = features[0]          # stem      → 48 ch,  /2
        self.enc1 = features[1]          # block1    → 24 ch,  /2
        self.enc2 = features[2]          # block2    → 32 ch,  /4
        self.enc3 = features[3]          # block3    → 56 ch,  /8
        self.enc4 = nn.Sequential(
            features[4], features[5]
        )                                # block4+5  → 160 ch, /16
        self.enc5 = nn.Sequential(
            features[6], features[7], features[8]
        )                                # block6+top→ 1792 ch,/32

        # Decoder
        self.dec5 = DecoderBlock(1792, 160, 256)
        self.dec4 = DecoderBlock(256,  56,  128)
        self.dec3 = DecoderBlock(128,  32,   64)
        self.dec2 = DecoderBlock(64,   24,   32)
        self.dec1 = DecoderBlock(32,   48,   16)
        self.dec0 = DecoderBlock(16,    0,   16)  # skip yok, orijinal boyuta çık

        self.final = nn.Conv2d(16, out_channels, 1)

    def forward(self, x):
        # Encoder
        e0 = self.enc0(x)    # /2
        e1 = self.enc1(e0)   # /2
        e2 = self.enc2(e1)   # /4
        e3 = self.enc3(e2)   # /8
        e4 = self.enc4(e3)   # /16
        e5 = self.enc5(e4)   # /32

        # Decoder
        d5 = self.dec5(e5, e4)
        d4 = self.dec4(d5, e3)
        d3 = self.dec3(d4, e2)
        d2 = self.dec2(d3, e1)
        d1 = self.dec1(d2, e0)
        d0 = self.dec0(d1)

        # Orijinal boyuta getir
        if d0.shape[2:] != x.shape[2:]:
            d0 = TF.resize(d0, size=x.shape[2:])

        return self.final(d0)


# ========== LOSS ==========

class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        pred_sig = torch.sigmoid(pred)
        intersection = (pred_sig * target).sum(dim=(2, 3))
        dice_loss = 1 - (2 * intersection + 1) / (
            pred_sig.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + 1
        )
        return bce_loss + dice_loss.mean()


# ========== METRİK ==========

def compute_iou(pred, target, threshold=0.5):
    pred_bin = (torch.sigmoid(pred) > threshold).float()
    intersection = (pred_bin * target).sum()
    union = pred_bin.sum() + target.sum() - intersection
    return (intersection + 1e-6) / (union + 1e-6)


# ========== EĞİTİM ==========

def train():
    print(f"Cihaz: {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()

    samples   = load_samples()
    val_size  = int(len(samples) * VAL_SPLIT)
    val_samples   = samples[:val_size]
    train_samples = samples[val_size:]
    print(f"Train: {len(train_samples)} | Val: {len(val_samples)}")

    train_ds = IDCardDataset(train_samples)
    val_ds   = IDCardDataset(val_samples)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)

    model     = EfficientUNet(pretrained=True).to(DEVICE)
    criterion = DiceBCELoss()

    # Encoder ve decoder için farklı LR
    encoder_params = list(model.enc0.parameters()) + list(model.enc1.parameters()) + \
                     list(model.enc2.parameters()) + list(model.enc3.parameters()) + \
                     list(model.enc4.parameters()) + list(model.enc5.parameters())
    decoder_params = list(model.dec5.parameters()) + list(model.dec4.parameters()) + \
                     list(model.dec3.parameters()) + list(model.dec2.parameters()) + \
                     list(model.dec1.parameters()) + list(model.dec0.parameters()) + \
                     list(model.final.parameters())

    optimizer = optim.AdamW([
        {"params": encoder_params, "lr": LR * 0.1},   # encoder daha yavaş
        {"params": decoder_params, "lr": LR},          # decoder daha hızlı
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-7)

    best_iou  = 0.0
    best_path = OUTPUT_DIR / "efficientunet_best.pth"

    for epoch in range(1, NUM_EPOCHS + 1):
        # --- Train ---
        model.train()
        train_loss = 0.0
        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS} [Train]"):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            preds = model(imgs)
            loss  = criterion(preds, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # --- Val ---
        model.eval()
        val_loss = 0.0
        val_iou  = 0.0
        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS} [Val]  "):
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                preds    = model(imgs)
                val_loss += criterion(preds, masks).item()
                val_iou  += compute_iou(preds, masks).item()
        val_loss /= len(val_loader)
        val_iou  /= len(val_loader)

        scheduler.step()

        print(f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), best_path)
            print(f"  ✅ En iyi model kaydedildi (IoU: {best_iou:.4f})")

    torch.save(model.state_dict(), OUTPUT_DIR / "efficientunet_last.pth")
    print(f"\n🎉 Eğitim tamamlandı! En iyi IoU: {best_iou:.4f}")
    print(f"Model: {best_path}")


if __name__ == "__main__":
    train()