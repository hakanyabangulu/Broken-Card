"""
model_zoo.py
------------
Tüm U-Net varyantlarını içerir:
  - EfficientUNet  (EfficientNet-B4 encoder)
  - ResNetUNet     (ResNet-34 encoder)
  - MobileUNet     (MobileNetV3-Large encoder)

Kullanım:
    from model_zoo import EfficientUNet, ResNetUNet, MobileUNet
"""

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from torchvision import models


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


class DecoderBlock(nn.Module):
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
# 1. EfficientNet-B4 + U-Net
# ─────────────────────────────────────────

class EfficientUNet(nn.Module):
    def __init__(self, out_channels=1, pretrained=True):
        super().__init__()
        weights  = models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b4(weights=weights).features

        self.enc0 = backbone[0]                          # 48 ch  /2
        self.enc1 = backbone[1]                          # 24 ch  /2
        self.enc2 = backbone[2]                          # 32 ch  /4
        self.enc3 = backbone[3]                          # 56 ch  /8
        self.enc4 = nn.Sequential(backbone[4], backbone[5])  # 160 ch /16
        self.enc5 = nn.Sequential(backbone[6], backbone[7], backbone[8])  # 1792 ch /32

        self.dec5 = DecoderBlock(1792, 160, 256)
        self.dec4 = DecoderBlock(256,   56, 128)
        self.dec3 = DecoderBlock(128,   32,  64)
        self.dec2 = DecoderBlock(64,    24,  32)
        self.dec1 = DecoderBlock(32,    48,  16)
        self.dec0 = DecoderBlock(16,     0,  16)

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
# 2. ResNet-34 + U-Net
# ─────────────────────────────────────────

class ResNetUNet(nn.Module):
    """
    ResNet-34 skip kanalları:
      layer0 (stem) : 64  ch  /2
      layer1        : 64  ch  /4
      layer2        : 128 ch  /8
      layer3        : 256 ch  /16
      layer4        : 512 ch  /32
    """
    def __init__(self, out_channels=1, pretrained=True):
        super().__init__()
        weights  = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet34(weights=weights)

        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 64  /2
        self.pool = backbone.maxpool                                              #     /4
        self.enc1 = backbone.layer1   # 64  /4
        self.enc2 = backbone.layer2   # 128 /8
        self.enc3 = backbone.layer3   # 256 /16
        self.enc4 = backbone.layer4   # 512 /32

        self.bottleneck = ConvBnRelu(512, 1024)

        self.dec4 = DecoderBlock(1024, 256, 256)
        self.dec3 = DecoderBlock(256,  128, 128)
        self.dec2 = DecoderBlock(128,   64,  64)
        self.dec1 = DecoderBlock(64,    64,  32)
        self.dec0 = DecoderBlock(32,     0,  16)

        self.final = nn.Conv2d(16, out_channels, 1)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        b  = self.bottleneck(e4)

        d = self.dec4(b,  e3)
        d = self.dec3(d,  e2)
        d = self.dec2(d,  e1)
        d = self.dec1(d,  e0)
        d = self.dec0(d)

        if d.shape[2:] != x.shape[2:]:
            d = TF.resize(d, size=x.shape[2:])
        return self.final(d)


# ─────────────────────────────────────────
# 3. MobileNetV3-Large + U-Net
# ─────────────────────────────────────────

class MobileUNet(nn.Module):
    """
    MobileNetV3-Large skip kanalları (features indeksleri):
      features[0]  : 16  ch  /2
      features[3]  : 24  ch  /4
      features[6]  : 40  ch  /8
      features[12] : 112 ch  /16
      features[16] : 960 ch  /32
    """
    def __init__(self, out_channels=1, pretrained=True):
        super().__init__()
        weights  = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        features = models.mobilenet_v3_large(weights=weights).features

        self.enc0  = features[0]                              # 16  /2
        self.enc1  = nn.Sequential(*features[1:4])            # 24  /4
        self.enc2  = nn.Sequential(*features[4:7])            # 40  /8
        self.enc3  = nn.Sequential(*features[7:13])           # 112 /16
        self.enc4  = nn.Sequential(*features[13:])            # 960 /32

        self.dec4 = DecoderBlock(960, 112,  256)
        self.dec3 = DecoderBlock(256,  40,  128)
        self.dec2 = DecoderBlock(128,  24,   64)
        self.dec1 = DecoderBlock(64,   16,   32)
        self.dec0 = DecoderBlock(32,    0,   16)

        self.final = nn.Conv2d(16, out_channels, 1)

    def forward(self, x):
        e0 = self.enc0(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        d = self.dec4(e4, e3)
        d = self.dec3(d,  e2)
        d = self.dec2(d,  e1)
        d = self.dec1(d,  e0)
        d = self.dec0(d)

        if d.shape[2:] != x.shape[2:]:
            d = TF.resize(d, size=x.shape[2:])
        return self.final(d)