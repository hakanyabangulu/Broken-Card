import os
import cv2
import numpy as np
import random
from pathlib import Path
from tqdm import tqdm

# ================= CONFIG =================
SRC_BROKEN_IMGS  = Path("/home/argeyz/Desktop/Broken_ID/Broken/JPEGImages/broken")
SRC_BROKEN_MASKS = Path("/home/argeyz/Desktop/Broken_ID/Broken/SegmentationClass/broken")

SRC_NOTBROKEN_IMGS  = Path("/home/argeyz/Desktop/Broken_ID/not_broken/images")
SRC_NOTBROKEN_MASKS = Path("/home/argeyz/Desktop/Broken_ID/not_broken/masks")

DST_ROOT = Path("/home/argeyz/Desktop/Broken_ID/augmented_dataset")

N_AUG_BROKEN    = 7   # Kırıklar için daha fazla augment
N_AUG_NOTBROKEN = 4   # Sağlamlar için daha az
SAVE_ORIGINAL   = True

random.seed(42)
# ==========================================


def convert_voc_to_binary(mask_path):
    """PASCAL VOC maskesini (0/16) binary (0/1) yapar."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    return (mask > 0).astype(np.uint8)


def load_binary_mask(mask_path):
    """Normal binary mask yükler."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    return (mask > 127).astype(np.uint8)


# ========== BROKEN İÇİN AUGMENTLAR ==========

def aug_rotate(img, mask):
    """Hafif rotasyon — kimlik kartı perspektifi."""
    angle = random.uniform(-10, 10)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img_rot  = cv2.warpAffine(img,  M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    mask_rot = cv2.warpAffine(mask, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img_rot, mask_rot


def aug_brightness_contrast(img, mask):
    """Parlaklık ve kontrast değişimi."""
    alpha = random.uniform(0.7, 1.3)
    beta  = random.uniform(-15, 15)
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta), mask


def aug_clahe(img, mask):
    """Lokal kontrast artırma — ince çatlakları daha belirgin yapar."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=random.uniform(2.0, 4.0), tileGridSize=(8, 8))
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge([l_clahe, a, b])
    img_out = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    return img_out, mask


def aug_sharpen(img, mask):
    """Keskinleştirme — çatlak kenarlarını belirginleştirir."""
    strength = random.uniform(0.5, 1.5)
    kernel = np.array([
        [ 0, -1,  0],
        [-1,  5, -1],
        [ 0, -1,  0]
    ], dtype=np.float32)
    kernel = np.eye(3, dtype=np.float32) * (1 - strength) + kernel * strength
    img_out = cv2.filter2D(img, -1, kernel)
    img_out = np.clip(img_out, 0, 255).astype(np.uint8)
    return img_out, mask


def aug_gaussian_noise(img, mask):
    """Gerçek dünya gürültüsü ekler."""
    noise = np.random.normal(0, random.uniform(5, 20), img.shape).astype(np.float32)
    img_out = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img_out, mask


def aug_motion_blur(img, mask):
    """Hareket bulanıklığı — bulanık çekim koşulları."""
    size = random.choice([3, 5, 7])
    kernel = np.zeros((size, size), dtype=np.float32)
    if random.random() > 0.5:
        kernel[size // 2, :] = 1.0 / size   # yatay
    else:
        kernel[:, size // 2] = 1.0 / size   # dikey
    img_out = cv2.filter2D(img, -1, kernel)
    return img_out, mask


def aug_elastic_distortion(img, mask):
    """Elastik bozulma — çatlak şekillerinde varyasyon üretir."""
    h, w = img.shape[:2]
    alpha = random.uniform(20, 40)
    sigma = random.uniform(4, 6)

    dx = cv2.GaussianBlur(
        (np.random.rand(h, w) * 2 - 1).astype(np.float32), (0, 0), sigma
    ) * alpha
    dy = cv2.GaussianBlur(
        (np.random.rand(h, w) * 2 - 1).astype(np.float32), (0, 0), sigma
    ) * alpha

    x, y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = np.clip(x + dx, 0, w - 1).astype(np.float32)
    map_y = np.clip(y + dy, 0, h - 1).astype(np.float32)

    img_out  = cv2.remap(img,  map_x, map_y, cv2.INTER_LINEAR,  borderMode=cv2.BORDER_REFLECT)
    mask_out = cv2.remap(mask.astype(np.float32), map_x, map_y,
                         cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img_out, mask_out.astype(np.uint8)


def aug_jpeg_compression(img, mask):
    """JPEG sıkıştırma artefaktları."""
    quality = random.randint(45, 75)
    result, encimg = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if result:
        return cv2.imdecode(encimg, 1), mask
    return img, mask


def aug_resize_chain(img, mask):
    """Küçült-büyüt zinciri — düşük çözünürlük simülasyonu."""
    h, w  = img.shape[:2]
    scale = random.uniform(0.6, 0.8)
    sw, sh = int(w * scale), int(h * scale)
    img_s    = cv2.resize(img,  (sw, sh), interpolation=cv2.INTER_AREA)
    mask_s   = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    img_back  = cv2.resize(img_s,  (w, h), interpolation=cv2.INTER_CUBIC)
    mask_back = cv2.resize(mask_s, (w, h), interpolation=cv2.INTER_NEAREST)
    return img_back, mask_back


# Broken için tüm augmentlar (flip YOK — kimlik kartı yönü sabit)
AUGMENTATIONS_BROKEN = [
    aug_rotate,
    aug_brightness_contrast,
    aug_clahe,
    aug_sharpen,
    aug_gaussian_noise,
    aug_motion_blur,
    aug_elastic_distortion,
    aug_jpeg_compression,
    aug_resize_chain,
]

# Not_broken için hafif augmentlar
AUGMENTATIONS_NOTBROKEN = [
    aug_rotate,
    aug_brightness_contrast,
    aug_gaussian_noise,
    aug_jpeg_compression,
]


# ========== YARDIMCI FONKSİYONLAR ==========

def save_pair(img, mask, img_path, mask_path):
    cv2.imwrite(str(img_path),  img)
    cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))


def get_files(src_dir):
    return [f for f in os.listdir(src_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))]


# ========== ANA İŞLEMCİLER ==========

def process_broken():
    dst_img_dir  = DST_ROOT / "broken" / "images"
    dst_mask_dir = DST_ROOT / "broken" / "masks"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_mask_dir.mkdir(parents=True, exist_ok=True)

    files = get_files(SRC_BROKEN_IMGS)
    print(f"\nBroken işleniyor ({len(files)} görsel, {N_AUG_BROKEN} aug/görsel)...")
    skips = 0

    for f_name in tqdm(files):
        stem      = Path(f_name).stem
        img_path  = SRC_BROKEN_IMGS  / f_name
        mask_path = SRC_BROKEN_MASKS / (stem + ".png")

        if not mask_path.exists():
            skips += 1
            continue

        img  = cv2.imread(str(img_path))
        mask = convert_voc_to_binary(mask_path)

        if img is None or mask is None:
            skips += 1
            continue

        if SAVE_ORIGINAL:
            save_pair(img, mask,
                      dst_img_dir  / f"{stem}.jpg",
                      dst_mask_dir / f"{stem}.png")

        for i in range(N_AUG_BROKEN):
            aug_func = random.choice(AUGMENTATIONS_BROKEN)
            aug_img, aug_mask = aug_func(img, mask)
            save_pair(aug_img, aug_mask,
                      dst_img_dir  / f"{stem}_aug{i}.jpg",
                      dst_mask_dir / f"{stem}_aug{i}.png")

    print(f"Tamamlandı. {skips} görsel atlandı.")


def process_not_broken():
    dst_img_dir  = DST_ROOT / "not_broken" / "images"
    dst_mask_dir = DST_ROOT / "not_broken" / "masks"
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_mask_dir.mkdir(parents=True, exist_ok=True)

    files = get_files(SRC_NOTBROKEN_IMGS)
    print(f"\nNot_broken işleniyor ({len(files)} görsel, {N_AUG_NOTBROKEN} aug/görsel)...")
    skips = 0

    for f_name in tqdm(files):
        stem      = Path(f_name).stem
        img_path  = SRC_NOTBROKEN_IMGS  / f_name
        mask_path = SRC_NOTBROKEN_MASKS / (stem + ".png")

        if not mask_path.exists():
            skips += 1
            continue

        img  = cv2.imread(str(img_path))
        mask = load_binary_mask(mask_path)

        if img is None or mask is None:
            skips += 1
            continue

        if SAVE_ORIGINAL:
            save_pair(img, mask,
                      dst_img_dir  / f"{stem}.jpg",
                      dst_mask_dir / f"{stem}.png")

        for i in range(N_AUG_NOTBROKEN):
            aug_func = random.choice(AUGMENTATIONS_NOTBROKEN)
            aug_img, aug_mask = aug_func(img, mask)
            save_pair(aug_img, aug_mask,
                      dst_img_dir  / f"{stem}_aug{i}.jpg",
                      dst_mask_dir / f"{stem}_aug{i}.png")

    print(f"Tamamlandı. {skips} görsel atlandı.")


def main():
    print(f"Hedef klasör: {DST_ROOT}")
    process_broken()
    process_not_broken()

    broken_count     = len(list((DST_ROOT / "broken"     / "images").glob("*.jpg")))
    not_broken_count = len(list((DST_ROOT / "not_broken" / "images").glob("*.jpg")))
    total            = broken_count + not_broken_count

    print(f"\n✅ Augmentation tamamlandı!")
    print(f"   Broken:     {broken_count} görsel")
    print(f"   Not_broken: {not_broken_count} görsel")
    print(f"   Toplam:     {total} görsel")


if __name__ == "__main__":
    main()