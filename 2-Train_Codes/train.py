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

# ================= CONFIG =================
DATASET_ROOT = Path("/home/argeyz/Desktop/Broken_ID/0-Augmentation/augmented_dataset_v2")

OUTPUT_DIR   = Path("/home/argeyz/Desktop/Broken_ID/Version-2/model_UNet")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE     = 320
BATCH_SIZE   = 4
NUM_EPOCHS   = 80
LR           = 1e-4
VAL_SPLIT    = 0.2
NUM_WORKERS  = 2
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(42)
torch.manual_seed(42)
# ==========================================


# ========== DATASET ==========

class IDCardDataset(Dataset):
    def __init__(self, samples, augment=False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        img  = cv2.imread(str(img_path))
        img  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        img  = cv2.resize(img,  (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        # Binary mask
        mask = (mask > 127).astype(np.float32)

        # Numpy -> Tensor
        img_t  = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()

        # Normalize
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
            print(f"Uyarı: {img_dir} bulunamadı, atlanıyor.")
            continue

        for img_file in img_dir.glob("*.jpg"):
            mask_file = mask_dir / (img_file.stem + ".png")
            if mask_file.exists():
                samples.append((img_file, mask_file))

    random.shuffle(samples)
    print(f"Toplam örnek: {len(samples)}")
    return samples


# ========== U-NET ==========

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
        self.downs  = nn.ModuleList()
        self.ups    = nn.ModuleList()
        self.pool   = nn.MaxPool2d(2, 2)

        # Encoder
        ch = in_channels
        for f in features:
            self.downs.append(DoubleConv(ch, f))
            ch = f

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder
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
            x     = self.ups[i](x)
            skip  = skips[i // 2]
            if x.shape != skip.shape:
                x = TF.resize(x, size=skip.shape[2:])
            x = torch.cat([skip, x], dim=1)
            x = self.ups[i + 1](x)

        return self.final(x)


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


# ========== METRİKLER ==========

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

    # Veri yükle
    samples  = load_samples()
    val_size = int(len(samples) * VAL_SPLIT)
    val_samples   = samples[:val_size]
    train_samples = samples[val_size:]

    print(f"Train: {len(train_samples)} | Val: {len(val_samples)}")

    train_ds = IDCardDataset(train_samples, augment=True)
    val_ds   = IDCardDataset(val_samples,   augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)

    # Model
    model     = UNet().to(DEVICE)
    criterion = DiceBCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    best_iou  = 0.0
    best_path = OUTPUT_DIR / "unet_best.pth"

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

        # En iyi modeli kaydet
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), best_path)
            print(f"  ✅ En iyi model kaydedildi (IoU: {best_iou:.4f})")

    # Son modeli de kaydet
    torch.save(model.state_dict(), OUTPUT_DIR / "unet_last.pth")
    print(f"\n🎉 Eğitim tamamlandı! En iyi IoU: {best_iou:.4f}")
    print(f"Model kaydedildi: {best_path}")


if __name__ == "__main__":
    train()