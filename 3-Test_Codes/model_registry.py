"""
model_registry.py
-----------------
Tüm model mimarilerini ve yükleme fonksiyonunu içerir.

Model → Mimari → .pth key yapısı:
  efficientnet → EfficientUNet  → enc0..enc5, dec0..dec5 (.upsample)
  resnet34     → ResNetUNet     → enc0..enc4, dec0..dec4 (.up)
  mobilenet    → MobileUNet     → enc0..enc4, dec0..dec4 (.up)
  unet         → VanillaUNet   → downs, ups, bottleneck, final

Kullanım:
    from model_registry import load_model, MODEL_CONFIG, DEVICE
"""

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision import models
from pathlib import Path

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_BASE = Path("/home/argeyz/Desktop/Broken_ID/Version-2")

MODEL_CONFIG = {
    "efficientnet": {
        "class":   "EfficientUNet",
        "weights": MODEL_BASE / "model_efficientnet" / "efficientunet_best.pth",
    },
    "resnet34": {
        "class":   "ResNetUNet",
        "weights": MODEL_BASE / "model_resnet34" / "resnet34_best.pth",
    },
    "mobilenet": {
        "class":   "MobileUNet",
        "weights": MODEL_BASE / "model_mobilenet" / "mobilenet_best.pth",
    },
    "unet": {
        "class":   "VanillaUNet",
        "weights": MODEL_BASE / "model_UNet" / "unet_best.pth",
    },
}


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
    def forward(self, x): return self.net(x)


class DecoderBlockUp(nn.Module):
    """ResNetUNet ve MobileUNet için — key: .up ve .conv"""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up   = nn.ConvTranspose2d(in_ch, in_ch, 2, 2)
        self.conv = ConvBnRelu(in_ch + skip_ch, out_ch)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            if x.shape[2:] != skip.shape[2:]:
                x = TF.resize(x, size=skip.shape[2:])
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ─────────────────────────────────────────
# VanillaUNet  →  unet .pth
# keys: downs.X / ups.X / bottleneck / final
# ─────────────────────────────────────────

class VanillaUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1,
                 features=[64, 128, 256, 512]):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups   = nn.ModuleList()
        self.pool  = nn.MaxPool2d(2, 2)
        for feat in features:
            self.downs.append(ConvBnRelu(in_channels, feat))
            in_channels = feat
        self.bottleneck = ConvBnRelu(features[-1], features[-1] * 2)
        for feat in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feat * 2, feat, 2, 2))
            self.ups.append(ConvBnRelu(feat * 2, feat))
        self.final = nn.Conv2d(features[0], out_channels, 1)

    def forward(self, x):
        skips = []
        for down in self.downs:
            x = down(x); skips.append(x); x = self.pool(x)
        x     = self.bottleneck(x)
        skips = skips[::-1]
        for i in range(0, len(self.ups), 2):
            x    = self.ups[i](x)
            skip = skips[i // 2]
            if x.shape != skip.shape:
                x = TF.resize(x, size=skip.shape[2:])
            x = torch.cat([x, skip], dim=1)
            x = self.ups[i + 1](x)
        return self.final(x)


# ─────────────────────────────────────────
# ResNetUNet  →  resnet34 .pth
# keys: enc0..enc4, dec0..dec4 (.up & .conv)
# ─────────────────────────────────────────

class ResNetUNet(nn.Module):
    def __init__(self, out_channels=1, pretrained=False):
        super().__init__()
        weights  = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet34(weights=weights)

        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.enc1 = backbone.layer1   # 64  ch
        self.enc2 = backbone.layer2   # 128 ch
        self.enc3 = backbone.layer3   # 256 ch
        self.enc4 = backbone.layer4   # 512 ch

        self.bottleneck = ConvBnRelu(512, 1024)

        self.dec4 = DecoderBlockUp(1024, 256, 256)
        self.dec3 = DecoderBlockUp(256,  128, 128)
        self.dec2 = DecoderBlockUp(128,   64,  64)
        self.dec1 = DecoderBlockUp(64,    64,  32)
        self.dec0 = DecoderBlockUp(32,     0,  16)

        self.final = nn.Conv2d(16, out_channels, 1)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        b  = self.bottleneck(e4)
        d  = self.dec4(b,  e3)
        d  = self.dec3(d,  e2)
        d  = self.dec2(d,  e1)
        d  = self.dec1(d,  e0)
        d  = self.dec0(d)
        if d.shape[2:] != x.shape[2:]:
            d = TF.resize(d, size=x.shape[2:])
        return self.final(d)


# ─────────────────────────────────────────
# MobileUNet  →  mobilenet .pth
# keys: enc0..enc4, dec0..dec4 (.up & .conv)
# ─────────────────────────────────────────

class MobileUNet(nn.Module):
    """
    MobileNetV3-Large encoder + U-Net decoder
    keys: enc0..enc4, dec0..dec4 (.up & .conv), final
    """
    def __init__(self, out_channels=1, pretrained=False):
        super().__init__()
        weights  = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        features = models.mobilenet_v3_large(weights=weights).features

        self.enc0 = features[0]                    # 16  /2
        self.enc1 = nn.Sequential(*features[1:4])  # 24  /4
        self.enc2 = nn.Sequential(*features[4:7])  # 40  /8
        self.enc3 = nn.Sequential(*features[7:13]) # 112 /16
        self.enc4 = nn.Sequential(*features[13:])  # 960 /32

        self.dec4 = DecoderBlockUp(960, 112, 256)
        self.dec3 = DecoderBlockUp(256,  40, 128)
        self.dec2 = DecoderBlockUp(128,  24,  64)
        self.dec1 = DecoderBlockUp(64,   16,  32)
        self.dec0 = DecoderBlockUp(32,    0,  16)

        self.final = nn.Conv2d(16, out_channels, 1)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d  = self.dec4(e4, e3)
        d  = self.dec3(d,  e2)
        d  = self.dec2(d,  e1)
        d  = self.dec1(d,  e0)
        d  = self.dec0(d)
        if d.shape[2:] != x.shape[2:]:
            d = TF.resize(d, size=x.shape[2:])
        return self.final(d)


# ─────────────────────────────────────────
# EfficientUNet  →  efficientnet .pth
# keys: enc0..enc5, dec0..dec5 (.upsample & .conv)
# ─────────────────────────────────────────

class EfficientDecoderBlock(nn.Module):
    """EfficientUNet için — key: .upsample ve .conv"""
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
        self.enc0 = backbone[0]; self.enc1 = backbone[1]
        self.enc2 = backbone[2]; self.enc3 = backbone[3]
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
        e0=self.enc0(x); e1=self.enc1(e0); e2=self.enc2(e1)
        e3=self.enc3(e2); e4=self.enc4(e3); e5=self.enc5(e4)
        d=self.dec5(e5,e4); d=self.dec4(d,e3); d=self.dec3(d,e2)
        d=self.dec2(d,e1);  d=self.dec1(d,e0); d=self.dec0(d)
        if d.shape[2:] != x.shape[2:]:
            d = TF.resize(d, size=x.shape[2:])
        return self.final(d)


# ─────────────────────────────────────────
# Tek yükleme fonksiyonu
# ─────────────────────────────────────────

_CLASS_MAP = {
    "EfficientUNet": EfficientUNet,
    "ResNetUNet":    ResNetUNet,
    "MobileUNet":    MobileUNet,
    "VanillaUNet":   VanillaUNet,
}

def load_model(model_name: str, verbose: bool = True) -> nn.Module:
    cfg   = MODEL_CONFIG[model_name]
    cls   = _CLASS_MAP[cfg["class"]]
    model = cls().to(DEVICE)
    sd    = torch.load(cfg["weights"], map_location=DEVICE, weights_only=False)
    model.load_state_dict(sd)
    model.eval()
    if verbose:
        print(f"✅ {model_name} ({cfg['class']}) yüklendi: {cfg['weights'].name}")
    return model