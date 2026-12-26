"""
train.py
--------
ResNet-34 ve MobileNetV3 backbone'lu U-Net eğitimi.
EfficientNet için train_efficientunet.py kullanın.

Kullanım:
    python train.py --model resnet34
    python train.py --model mobilenet
    python train.py --model resnet34 --patience 15
"""

import os
import cv2
import numpy as np
import random
import argparse
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from model_zoo import ResNetUNet, MobileUNet

# ================= CONFIG =================
DATASET_ROOT = Path("/home/argeyz/Desktop/Broken_ID/0-Augmentation/augmented_dataset_v2")
OUTPUT_BASE  = Path("/home/argeyz/Desktop/Broken_ID/Version-2")

IMG_SIZE     = 320
BATCH_SIZE   = 4
NUM_EPOCHS   = 80
NUM_WORKERS  = 2
VAL_SPLIT    = 0.2
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

# Early stopping
PATIENCE     = 10       # kaç epoch iyileşme olmazsa dur
MIN_DELTA    = 0.0005   # "iyileşme" sayılması için minimum IoU artışı

LR_MAP = {
    "resnet34":  1e-4,
    "mobilenet": 1e-4,
}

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


# ========== LOSS ==========

class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, target):
        bce   = self.bce(pred, target)
        sig   = torch.sigmoid(pred)
        inter = (sig * target).sum(dim=(2, 3))
        dice  = 1 - (2 * inter + 1) / (sig.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + 1)
        return bce + dice.mean()


def compute_iou(pred, target, threshold=0.5):
    pred_bin = (torch.sigmoid(pred) > threshold).float()
    inter    = (pred_bin * target).sum()
    union    = pred_bin.sum() + target.sum() - inter
    return (inter + 1e-6) / (union + 1e-6)


# ========== EARLY STOPPING ==========

class EarlyStopping:
    def __init__(self, patience: int, min_delta: float, path: Path):
        self.patience   = patience
        self.min_delta  = min_delta
        self.path       = path
        self.best_score = None
        self.counter    = 0
        self.stopped    = False

    def step(self, score: float, model: nn.Module) -> bool:
        """
        score: izlenen metrik (IoU — yüksek = iyi)
        Dönüş: True ise eğitimi durdur.
        """
        if self.best_score is None:
            self.best_score = score
            self._save(model, score)

        elif score < self.best_score + self.min_delta:
            self.counter += 1
            print(f"  ⏳ Early stopping: {self.counter}/{self.patience} "
                  f"(best IoU: {self.best_score:.4f})")
            if self.counter >= self.patience:
                self.stopped = True
                print(f"  🛑 Early stopping tetiklendi! "
                      f"En iyi IoU: {self.best_score:.4f}")
                return True
        else:
            self.best_score = score
            self._save(model, score)
            self.counter = 0

        return False

    def _save(self, model: nn.Module, score: float):
        torch.save(model.state_dict(), self.path)
        print(f"  ✅ En iyi model kaydedildi (IoU: {score:.4f})")


# ========== EĞİTİM ==========

def train(model_name: str, patience: int):
    print(f"\n{'='*50}")
    print(f"Model   : {model_name.upper()}")
    print(f"Cihaz   : {DEVICE}")
    print(f"Patience: {patience}  |  Min delta: {MIN_DELTA}")
    if DEVICE == "cuda":
        print(f"GPU     : {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()
    print(f"{'='*50}\n")

    output_dir = OUTPUT_BASE / f"model_{model_name}"
    output_dir.mkdir(parents=True, exist_ok=True)

    samples       = load_samples()
    val_size      = int(len(samples) * VAL_SPLIT)
    val_samples   = samples[:val_size]
    train_samples = samples[val_size:]
    print(f"Train: {len(train_samples)} | Val: {len(val_samples)}\n")

    train_loader = DataLoader(IDCardDataset(train_samples), batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(IDCardDataset(val_samples),   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    if model_name == "resnet34":
        model = ResNetUNet(pretrained=True).to(DEVICE)
    elif model_name == "mobilenet":
        model = MobileUNet(pretrained=True).to(DEVICE)
    else:
        raise ValueError(f"Bilinmeyen model: {model_name}")

    best_path     = output_dir / f"{model_name}_best.pth"
    early_stopper = EarlyStopping(patience=patience,
                                  min_delta=MIN_DELTA,
                                  path=best_path)

    lr        = LR_MAP[model_name]
    criterion = DiceBCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-7)

    for epoch in range(1, NUM_EPOCHS + 1):
        # ── Train ──
        model.train()
        train_loss = 0.0
        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS} [Train]"):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # ── Val ──
        model.eval()
        val_loss = val_iou = 0.0
        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc=f"Epoch {epoch}/{NUM_EPOCHS} [Val]  "):
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                preds     = model(imgs)
                val_loss += criterion(preds, masks).item()
                val_iou  += compute_iou(preds, masks).item()
        val_loss /= len(val_loader)
        val_iou  /= len(val_loader)

        scheduler.step()

        print(f"Epoch {epoch:03d} | Train: {train_loss:.4f} | "
              f"Val: {val_loss:.4f} | IoU: {val_iou:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")

        # ── Early stopping kontrolü ──
        if early_stopper.step(val_iou, model):
            break

    torch.save(model.state_dict(), output_dir / f"{model_name}_last.pth")
    print(f"\n🎉 Tamamlandı! En iyi IoU: {early_stopper.best_score:.4f}")
    print(f"Model: {best_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        choices=["resnet34", "mobilenet"])
    parser.add_argument("--patience", type=int, default=PATIENCE,
                        help=f"Early stopping patience (varsayılan: {PATIENCE})")
    args = parser.parse_args()
    train(args.model, args.patience)