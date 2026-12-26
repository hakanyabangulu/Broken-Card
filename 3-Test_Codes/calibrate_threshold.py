"""
calibrate_threshold.py
----------------------
4 model için optimal crack_ratio threshold'u F1 maximize ederek bulur.

Kullanım:
    python calibrate_threshold.py --model unet
    python calibrate_threshold.py --model efficientnet
    python calibrate_threshold.py --all
"""

import cv2
import numpy as np
import torch
import json
import argparse
from pathlib import Path
from tqdm import tqdm

from model_registry import load_model, MODEL_CONFIG, DEVICE

# ================= CONFIG =================
DATASET_ROOT  = Path("/home/argeyz/Desktop/Broken_ID/Data")
OUTPUT_DIR    = Path("/home/argeyz/Desktop/Broken_ID/Calibration")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE      = 320
SEG_THRESHOLD = 0.3
CRACK_RATIOS  = np.arange(0.0001, 0.1001, 0.00001)
# ==========================================


def preprocess(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_r   = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    t       = torch.from_numpy(img_r.transpose(2, 0, 1)).float() / 255.0
    mean    = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std     = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((t - mean) / std).unsqueeze(0)


def collect_crack_ratios(model):
    records = []
    for split in ["broken", "not_broken"]:
        img_dir  = DATASET_ROOT / split / "images"
        gt_label = 1 if split == "broken" else 0
        if not img_dir.exists():
            print(f"⚠️  {img_dir} bulunamadı, atlanıyor.")
            continue
        files = (list(img_dir.glob("*.jpg")) +
                 list(img_dir.glob("*.jpeg")) +
                 list(img_dir.glob("*.png")))
        print(f"  {split}: {len(files)} görsel")
        for img_path in tqdm(files, desc=f"  {split:12s}"):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            with torch.no_grad():
                inp  = preprocess(img_bgr).to(DEVICE)
                prob = torch.sigmoid(model(inp)).squeeze().cpu().numpy()
            pred_mask   = (prob > SEG_THRESHOLD).astype(np.uint8)
            crack_ratio = float(pred_mask.sum() / pred_mask.size)
            records.append({"crack_ratio": crack_ratio, "gt_label": gt_label})

    b  = sum(1 for r in records if r["gt_label"] == 1)
    nb = sum(1 for r in records if r["gt_label"] == 0)
    print(f"\n  Toplam: {len(records)} → Kırık: {b} | Sağlam: {nb}")
    return records


def evaluate_at_ratio(records, threshold):
    tp = fp = fn = tn = 0
    for r in records:
        pred = 1 if r["crack_ratio"] >= threshold else 0
        gt   = r["gt_label"]
        if   pred == 1 and gt == 1: tp += 1
        elif pred == 1 and gt == 0: fp += 1
        elif pred == 0 and gt == 1: fn += 1
        else:                        tn += 1
    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    accuracy  = (tp + tn) / (tp + fp + fn + tn + 1e-8) * 100
    return {"threshold": float(threshold), "f1": float(f1),
            "precision": float(precision), "recall": float(recall),
            "accuracy": float(accuracy),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def calibrate_model(model_name):
    if not MODEL_CONFIG[model_name]["weights"].exists():
        print(f"⚠️  {model_name} ağırlığı bulunamadı: {MODEL_CONFIG[model_name]['weights']}")
        return None

    print(f"\n{'='*56}")
    print(f"  Kalibrasyon: {model_name.upper()}")
    print(f"{'='*56}")

    model   = load_model(model_name)
    records = collect_crack_ratios(model)
    if not records:
        return None

    results = [evaluate_at_ratio(records, t) for t in CRACK_RATIOS]
    best    = max(results, key=lambda x: x["f1"])

    print(f"\n{'─'*76}")
    print(f"  {'Threshold':>10} {'F1':>8} {'Precision':>10} {'Recall':>8} "
          f"{'Acc%':>7} {'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5}")
    print(f"{'─'*76}")
    for i, r in enumerate(results):
        is_best = r["threshold"] == best["threshold"]
        if i % 10 == 0 or is_best:
            marker = "  ← EN İYİ" if is_best else ""
            print(f"  {r['threshold']:>10.4f} {r['f1']:>8.4f} "
                  f"{r['precision']:>10.4f} {r['recall']:>8.4f} "
                  f"{r['accuracy']:>7.1f} {r['tp']:>5} {r['fp']:>5} "
                  f"{r['fn']:>5} {r['tn']:>5}{marker}")
    print(f"{'─'*76}")

    print(f"\n  🏆 En iyi threshold : {best['threshold']:.4f}")
    print(f"     F1              : {best['f1']:.4f}")
    print(f"     Precision       : {best['precision']:.4f}")
    print(f"     Recall          : {best['recall']:.4f}")
    print(f"     Accuracy        : {best['accuracy']:.1f}%")
    print(f"     TP:{best['tp']}  FP:{best['fp']}  FN:{best['fn']}  TN:{best['tn']}")

    calib_path = OUTPUT_DIR / f"{model_name}_calibration.json"
    with open(calib_path, "w") as f:
        json.dump({
            "model":            model_name,
            "seg_threshold":    SEG_THRESHOLD,
            "best_crack_ratio": best["threshold"],
            "best_f1":          best["f1"],
            "best_precision":   best["precision"],
            "best_recall":      best["recall"],
            "best_accuracy":    best["accuracy"],
            "all_results":      results,
        }, f, indent=2)

    print(f"\n  ✅ Kaydedildi: {calib_path}")
    print(f"  accuracy_check_tta.py'de kullan:")
    print(f"     CRACK_RATIO = {best['threshold']:.4f}   # {model_name}")
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str,
                        choices=list(MODEL_CONFIG.keys()),
                        default="efficientnet")
    parser.add_argument("--all", action="store_true", help="Tüm modelleri kalibre et")
    args = parser.parse_args()

    print(f"Cihaz         : {DEVICE}")
    print(f"SEG_THRESHOLD : {SEG_THRESHOLD}")
    print(f"Data          : {DATASET_ROOT}")

    if args.all:
        for m in MODEL_CONFIG:
            calibrate_model(m)
    else:
        calibrate_model(args.model)