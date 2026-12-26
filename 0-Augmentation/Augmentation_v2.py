"""
augment_v2.py
-------------
Kırık kimlik kartı tespiti için geliştirilmiş augmentation pipeline.

Temel iyileştirmeler:
  1. Sınıf dengesi   — broken/not_broken aynı sayıya getirilir
  2. Crack-aware aug — ince çizgisel yapılara özel teknikler
  3. CutOut          — modelin çatlak parçasına değil tamamına bakmasını sağlar
  4. Yatay flip      — kimlik kartları için güvenli, 2x veri
  5. Perspective     — farklı çekim açıları
  6. HSV jitter      — farklı kart rengi/ışık koşulları
  7. Elastic KALDIRILDI — ince çatlak maskelerini bozuyor

Kullanım:
    python augment_v2.py
    python augment_v2.py --target 3000   # sınıf başına hedef görsel sayısı
"""

import os
import cv2
import numpy as np
import random
import argparse
from pathlib import Path
from tqdm import tqdm

# ================= CONFIG =================
SRC_BROKEN_IMGS  = Path("/home/argeyz/Desktop/Broken_ID/Broken/JPEGImages/broken")
SRC_BROKEN_MASKS = Path("/home/argeyz/Desktop/Broken_ID/Broken/SegmentationClass/broken")

SRC_NOTBROKEN_IMGS  = Path("/home/argeyz/Desktop/Broken_ID/not_broken/images")
SRC_NOTBROKEN_MASKS = Path("/home/argeyz/Desktop/Broken_ID/not_broken/masks")

DST_ROOT = Path("/home/argeyz/Desktop/Broken_ID/augmented_dataset_v2")

# Her sınıf için hedef görsel sayısı (otomatik dengeleme)
TARGET_PER_CLASS = 2500

random.seed(42)
np.random.seed(42)
# ==========================================


# ─────────────────────────────────────────
# MASK YÜKLEME
# ─────────────────────────────────────────

def convert_voc_to_binary(mask_path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    return (mask > 0).astype(np.uint8)

def load_binary_mask(mask_path):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    return (mask > 127).astype(np.uint8)


# ─────────────────────────────────────────
# TEMEL AUGMENTASYONLAR (mask-safe)
# ─────────────────────────────────────────

def aug_hflip(img, mask):
    """Yatay flip — kimlik kartlarında güvenli."""
    return cv2.flip(img, 1), cv2.flip(mask, 1)


def aug_rotate(img, mask):
    """Hafif rotasyon."""
    angle = random.uniform(-12, 12)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img_r  = cv2.warpAffine(img,  M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    mask_r = cv2.warpAffine(mask.astype(np.float32), M, (w, h),
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img_r, (mask_r > 0.5).astype(np.uint8)


def aug_perspective(img, mask):
    """Perspektif dönüşümü — farklı çekim açıları."""
    h, w = img.shape[:2]
    margin = random.uniform(0.03, 0.08)
    pts1 = np.float32([[0,0],[w,0],[0,h],[w,h]])
    pts2 = np.float32([
        [random.uniform(0, w*margin),    random.uniform(0, h*margin)],
        [w - random.uniform(0, w*margin), random.uniform(0, h*margin)],
        [random.uniform(0, w*margin),    h - random.uniform(0, h*margin)],
        [w - random.uniform(0, w*margin), h - random.uniform(0, h*margin)],
    ])
    M = cv2.getPerspectiveTransform(pts1, pts2)
    img_p  = cv2.warpPerspective(img,  M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    mask_p = cv2.warpPerspective(mask.astype(np.float32), M, (w, h),
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img_p, (mask_p > 0.5).astype(np.uint8)


def aug_brightness_contrast(img, mask):
    alpha = random.uniform(0.65, 1.4)
    beta  = random.uniform(-20, 20)
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta), mask


def aug_hsv_jitter(img, mask):
    """Renk tonu / doygunluk / parlaklık jitter — farklı kart renkleri."""
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    img_hsv[:,:,0] = np.clip(img_hsv[:,:,0] + random.uniform(-10, 10), 0, 180)
    img_hsv[:,:,1] = np.clip(img_hsv[:,:,1] * random.uniform(0.7, 1.3), 0, 255)
    img_hsv[:,:,2] = np.clip(img_hsv[:,:,2] * random.uniform(0.7, 1.3), 0, 255)
    return cv2.cvtColor(img_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR), mask


def aug_clahe(img, mask):
    """Lokal kontrast — ince çatlakları belirginleştirir."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=random.uniform(1.5, 4.0), tileGridSize=(8,8))
    lab_out = cv2.merge([clahe.apply(l), a, b])
    return cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR), mask


def aug_sharpen(img, mask):
    """Keskinleştirme — çatlak kenarlarını belirginleştirir."""
    s = random.uniform(0.4, 1.8)
    k = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=np.float32)
    k = np.eye(3,dtype=np.float32)*(1-s) + k*s
    return np.clip(cv2.filter2D(img,-1,k),0,255).astype(np.uint8), mask


def aug_gaussian_noise(img, mask):
    noise = np.random.normal(0, random.uniform(5, 25), img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32)+noise, 0, 255).astype(np.uint8), mask


def aug_motion_blur(img, mask):
    size = random.choice([3, 5, 7])
    k = np.zeros((size, size), dtype=np.float32)
    if random.random() > 0.5:
        k[size//2, :] = 1.0/size
    else:
        k[:, size//2] = 1.0/size
    return cv2.filter2D(img, -1, k), mask


def aug_jpeg_compression(img, mask):
    q = random.randint(40, 80)
    ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    return (cv2.imdecode(enc, 1) if ok else img), mask


def aug_resize_chain(img, mask):
    h, w = img.shape[:2]
    s = random.uniform(0.55, 0.80)
    sw, sh = max(32, int(w*s)), max(32, int(h*s))
    img_s   = cv2.resize(img,  (sw,sh), interpolation=cv2.INTER_AREA)
    mask_s  = cv2.resize(mask, (sw,sh), interpolation=cv2.INTER_NEAREST)
    return (cv2.resize(img_s,  (w,h), interpolation=cv2.INTER_CUBIC),
            cv2.resize(mask_s, (w,h), interpolation=cv2.INTER_NEAREST))


# ─────────────────────────────────────────
# CRACK-AWARE AUGMENTASYONLAR
# ─────────────────────────────────────────

def aug_crack_cutout(img, mask):
    """
    CutOut — rastgele bölgeleri siler.
    Modelin çatlağın TÜM uzunluğuna değil,
    lokal desenine bakmasını zorlar.
    Mask'e dokunmaz (öğrenme sinyali korunur).
    """
    img_out = img.copy()
    h, w    = img.shape[:2]
    n_cuts  = random.randint(2, 5)
    for _ in range(n_cuts):
        cut_h = random.randint(int(h*0.05), int(h*0.18))
        cut_w = random.randint(int(w*0.05), int(w*0.18))
        y1 = random.randint(0, h - cut_h)
        x1 = random.randint(0, w - cut_w)
        # Gri dolgu (siyah yerine — kart arka planına yakın)
        fill_val = random.randint(100, 200)
        img_out[y1:y1+cut_h, x1:x1+cut_w] = fill_val
    return img_out, mask


def aug_crack_emphasis(img, mask):
    """
    Sadece çatlak bölgesinde CLAHE + keskinleştirme uygular.
    Çatlak pikselleri daha belirgin, arka plan daha yumuşak.
    Not_broken görsellere uygulanmaz (mask boş olur, etki sıfır).
    """
    if mask.sum() == 0:
        return img, mask

    img_out = img.copy().astype(np.float32)

    # Maske çevresinde biraz dilate — geçiş bölgesi için
    kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask_d   = cv2.dilate(mask, kernel, iterations=2)

    # Çatlak bölgesinde keskinleştir
    s = random.uniform(0.8, 2.0)
    k = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=np.float32)
    k = np.eye(3,dtype=np.float32)*(1-s) + k*s
    img_sharp = cv2.filter2D(img, -1, k).astype(np.float32)

    m3 = mask_d[:,:,np.newaxis].astype(np.float32)
    img_out = img_out*(1-m3) + img_sharp*m3
    return np.clip(img_out, 0, 255).astype(np.uint8), mask


def aug_shadow_overlay(img, mask):
    """
    Rastgele gölge bandı — gerçek dünya çekim koşulları.
    Özellikle çatlakla karışabilen gölgelere karşı robust yapar.
    """
    img_out = img.copy().astype(np.float32)
    h, w    = img.shape[:2]

    # Rastgele çizgisel gölge
    n_shadows = random.randint(1, 3)
    for _ in range(n_shadows):
        x1 = random.randint(0, w)
        x2 = random.randint(0, w)
        shadow_mask = np.zeros((h, w), dtype=np.float32)
        pts = np.array([[x1,0],[x2,h],[
            min(x2+random.randint(20,80), w-1), h],
            [min(x1+random.randint(20,80), w-1), 0]], dtype=np.int32)
        cv2.fillPoly(shadow_mask, [pts], 1.0)
        shadow_alpha = random.uniform(0.3, 0.65)
        img_out = img_out * (1 - shadow_mask[:,:,np.newaxis] * shadow_alpha)

    return np.clip(img_out, 0, 255).astype(np.uint8), mask


def aug_gamma(img, mask):
    """Gamma düzeltme — farklı ekran/tarama koşulları."""
    gamma = random.uniform(0.6, 1.6)
    lut   = np.array([((i/255.0)**gamma)*255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut), mask


def aug_local_brightness(img, mask):
    """
    Lokal parlaklık değişimi — lens vignette veya spot ışık simülasyonu.
    """
    h, w = img.shape[:2]
    cx   = random.randint(w//4, 3*w//4)
    cy   = random.randint(h//4, 3*h//4)
    r    = random.randint(min(h,w)//4, min(h,w))
    strength = random.uniform(-0.4, 0.4)

    Y, X  = np.ogrid[:h, :w]
    dist  = np.sqrt((X-cx)**2 + (Y-cy)**2).astype(np.float32)
    gauss = np.exp(-dist**2 / (2*(r/2)**2))
    bright_map = 1.0 + strength * gauss

    img_out = np.clip(img.astype(np.float32) * bright_map[:,:,np.newaxis], 0, 255)
    return img_out.astype(np.uint8), mask


# ─────────────────────────────────────────
# AUGMENTASYON LİSTELERİ
# ─────────────────────────────────────────

# Broken: tüm auglar kullanılır
AUGS_BROKEN = [
    aug_hflip,
    aug_rotate,
    aug_perspective,
    aug_brightness_contrast,
    aug_hsv_jitter,
    aug_clahe,
    aug_sharpen,
    aug_gaussian_noise,
    aug_motion_blur,
    aug_jpeg_compression,
    aug_resize_chain,
    aug_crack_cutout,        # ← yeni: CutOut
    aug_crack_emphasis,      # ← yeni: çatlak vurgulama
    aug_shadow_overlay,      # ← yeni: gölge
    aug_gamma,               # ← yeni: gamma
    aug_local_brightness,    # ← yeni: lokal parlaklık
]

# Not_broken: shadow ve gamma ekle — gölge-çatlak karışımına karşı
AUGS_NOTBROKEN = [
    aug_hflip,
    aug_rotate,
    aug_brightness_contrast,
    aug_hsv_jitter,
    aug_gaussian_noise,
    aug_jpeg_compression,
    aug_shadow_overlay,      # ← yeni: gölge (FP azaltır)
    aug_gamma,               # ← yeni
    aug_local_brightness,    # ← yeni
    aug_crack_cutout,        # ← yeni: mask boş olduğundan zararsız
]

# Kombine augmentasyon: 2 aug zincirleme uygula
def apply_combo(img, mask, aug_list, n=2):
    chosen = random.sample(aug_list, min(n, len(aug_list)))
    for aug in chosen:
        img, mask = aug(img, mask)
    return img, mask


# ─────────────────────────────────────────
# KAYDETME
# ─────────────────────────────────────────

def save_pair(img, mask, img_path, mask_path):
    cv2.imwrite(str(img_path),  img)
    cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))


def get_files(src_dir):
    return [f for f in os.listdir(src_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))]


# ─────────────────────────────────────────
# ANA İŞLEMCİLER
# ─────────────────────────────────────────

def process_split(src_img_dir, src_mask_dir, dst_img_dir, dst_mask_dir,
                  aug_list, mask_loader, target_count, split_name):

    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_mask_dir.mkdir(parents=True, exist_ok=True)

    files = get_files(src_img_dir)
    print(f"\n{split_name}: {len(files)} orijinal görsel → hedef {target_count}")

    # Orijinalleri yükle
    samples = []
    skips   = 0
    for f_name in files:
        stem      = Path(f_name).stem
        img_path  = src_img_dir  / f_name
        mask_path = src_mask_dir / (stem + ".png")
        if not mask_path.exists():
            skips += 1; continue
        img  = cv2.imread(str(img_path))
        mask = mask_loader(mask_path)
        if img is None or mask is None:
            skips += 1; continue
        samples.append((stem, img, mask))

    print(f"  Yüklendi: {len(samples)} (atlandı: {skips})")
    if not samples:
        print("  ⚠️  Hiç örnek yok!")
        return

    # 1. Orijinalleri kaydet
    saved = 0
    for stem, img, mask in tqdm(samples, desc=f"  Orijinal"):
        save_pair(img, mask,
                  dst_img_dir  / f"{stem}.jpg",
                  dst_mask_dir / f"{stem}.png")
        saved += 1

    # 2. Augmente et — target_count'a ulaşana kadar
    aug_needed = target_count - saved
    if aug_needed <= 0:
        print(f"  Zaten {saved} görsel var, augmentasyon gerekmez.")
        return

    print(f"  {aug_needed} augmente görsel üretiliyor...")
    aug_idx = 0
    with tqdm(total=aug_needed, desc=f"  Augment") as pbar:
        while saved < target_count:
            # Rastgele bir orijinal seç
            stem, img, mask = random.choice(samples)

            # %40 ihtimalle 2 aug zincirle, %60 tekli aug
            if random.random() < 0.4:
                aug_img, aug_mask = apply_combo(img, mask, aug_list, n=2)
            else:
                aug_img, aug_mask = random.choice(aug_list)(img, mask)

            out_stem = f"{stem}_a{aug_idx}"
            save_pair(aug_img, aug_mask,
                      dst_img_dir  / f"{out_stem}.jpg",
                      dst_mask_dir / f"{out_stem}.png")
            saved   += 1
            aug_idx += 1
            pbar.update(1)

    print(f"  ✅ {saved} görsel kaydedildi.")


def main(target_per_class):
    print(f"Hedef klasör : {DST_ROOT}")
    print(f"Sınıf başına : {target_per_class} görsel (dengeli!)")

    process_split(
        src_img_dir  = SRC_BROKEN_IMGS,
        src_mask_dir = SRC_BROKEN_MASKS,
        dst_img_dir  = DST_ROOT / "broken" / "images",
        dst_mask_dir = DST_ROOT / "broken" / "masks",
        aug_list     = AUGS_BROKEN,
        mask_loader  = convert_voc_to_binary,
        target_count = target_per_class,
        split_name   = "BROKEN",
    )

    process_split(
        src_img_dir  = SRC_NOTBROKEN_IMGS,
        src_mask_dir = SRC_NOTBROKEN_MASKS,
        dst_img_dir  = DST_ROOT / "not_broken" / "images",
        dst_mask_dir = DST_ROOT / "not_broken" / "masks",
        aug_list     = AUGS_NOTBROKEN,
        mask_loader  = load_binary_mask,
        target_count = target_per_class,
        split_name   = "NOT_BROKEN",
    )

    b  = len(list((DST_ROOT/"broken"/"images").glob("*.jpg")))
    nb = len(list((DST_ROOT/"not_broken"/"images").glob("*.jpg")))
    print(f"\n✅ Tamamlandı!")
    print(f"   Broken     : {b}")
    print(f"   Not_broken : {nb}")
    print(f"   Toplam     : {b+nb}")
    print(f"\nEğitim için DATASET_ROOT'u güncelle:")
    print(f"   DATASET_ROOT = Path(\"{DST_ROOT}\")")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=TARGET_PER_CLASS,
                        help=f"Sınıf başına görsel sayısı (varsayılan: {TARGET_PER_CLASS})")
    args = parser.parse_args()
    main(args.target)