"""
accuracy_2stage_onnx.py
-----------------------
ResNet34 ONNX modeliyle 2 aşamalı karar sistemi.
PyTorch bağımlılığı sadece preprocess için — inference tamamen ONNX Runtime.

Kullanım:
    python accuracy_2stage_onnx.py
    python accuracy_2stage_onnx.py --model /yol/resnet34_best.onnx
    python accuracy_2stage_onnx.py --no-tta
    python accuracy_2stage_onnx.py --no-visuals
"""

import cv2
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm

try:
    import onnxruntime as ort
except ImportError:
    raise SystemExit("❌  onnxruntime kurulu değil: pip install onnxruntime")

from model_registry import MODEL_CONFIG   # sadece path için

# ================= CONFIG =================
DATASET_ROOT = Path("/home/argeyz/Desktop/Broken_ID/Data")
OUTPUT_DIR   = Path("/home/argeyz/Desktop/Broken_ID/results_2stage_onnx")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_ONNX = MODEL_CONFIG["resnet34"]["weights"].parent / "resnet34_best.onnx"

IMG_SIZE     = 320

# Segmentasyon eşikleri
HARD_THR     = 0.30
SOFT_LOW     = 0.03

# Normalize bölenler
HARD_NORM    = 0.0010
SOFT_NORM    = 0.0200
REGIONAL_NORM= 0.0020

# Ağırlıklar
W_HARD       = 1.00
W_SOFT       = 1.20
W_REGIONAL   = 0.50

QUALITY_MULT_MAX = 1.60
GRID_SIZE    = 4
THRESHOLD    = 0.65
# ==========================================

# ImageNet normalize sabitleri (float32)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


# ─── ONNX session ─────────────────────────

def build_session(onnx_path: Path) -> ort.InferenceSession:
    """GPU varsa CUDAExecutionProvider, yoksa CPU kullan."""
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers()
        else ["CPUExecutionProvider"]
    )
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    used = sess.get_providers()[0]
    print(f"  ONNX Runtime provider: {used}")
    return sess


# ─── Preprocessing ────────────────────────

def preprocess_np(img_bgr: np.ndarray) -> np.ndarray:
    """BGR → normalize float32 numpy [1,3,H,W]"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_r   = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    tensor  = img_r.transpose(2, 0, 1)   # HWC → CHW
    tensor  = (tensor - _MEAN) / _STD
    return tensor[np.newaxis].astype(np.float32)   # [1,3,H,W]


def rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    M    = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


# ─── Inference ────────────────────────────

def infer(sess: ort.InferenceSession, inp: np.ndarray) -> np.ndarray:
    """Ham logit → sigmoid → [H,W] numpy"""
    logit = sess.run(["output"], {"input": inp})[0]          # [1,1,H,W]
    prob  = 1.0 / (1.0 + np.exp(-logit))                     # sigmoid
    return prob[0, 0]                                         # [H,W]


def predict_tta(sess: ort.InferenceSession, img_bgr: np.ndarray) -> np.ndarray:
    preds = []
    preds.append(infer(sess, preprocess_np(img_bgr)))

    # Parlaklık artır / azalt
    preds.append(infer(sess, preprocess_np(
        cv2.convertScaleAbs(img_bgr, alpha=1.0, beta=20))))
    preds.append(infer(sess, preprocess_np(
        cv2.convertScaleAbs(img_bgr, alpha=1.0, beta=-20))))

    # Hafif rotasyon
    preds.append(infer(sess, preprocess_np(rotate_image(img_bgr,  5))))
    preds.append(infer(sess, preprocess_np(rotate_image(img_bgr, -5))))

    # CLAHE
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab   = cv2.merge([clahe.apply(l), a, b_ch])
    preds.append(infer(sess, preprocess_np(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))))

    return np.mean(preds, axis=0)   # [H,W]


def predict_single(sess: ort.InferenceSession, img_bgr: np.ndarray) -> np.ndarray:
    return infer(sess, preprocess_np(img_bgr))


# ─── Score hesaplama ──────────────────────

def compute_scores(prob: np.ndarray):
    hard_mask = (prob >= HARD_THR).astype(np.uint8)
    soft_mask = ((prob >= SOFT_LOW) & (prob < HARD_THR)).astype(np.uint8)

    hard_ratio = hard_mask.sum() / hard_mask.size
    soft_ratio = soft_mask.sum() / soft_mask.size

    h, w   = hard_mask.shape
    bh, bw = h // GRID_SIZE, w // GRID_SIZE
    max_regional = 0.0
    max_region   = None
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            y1, y2 = row * bh, (row + 1) * bh
            x1, x2 = col * bw, (col + 1) * bw
            region = hard_mask[y1:y2, x1:x2]
            ratio  = region.sum() / region.size
            if ratio > max_regional:
                max_regional = ratio
                max_region   = (y1, y2, x1, x2)

    return hard_ratio, soft_ratio, max_regional, max_region, hard_mask


def compute_quality_multiplier(img_bgr: np.ndarray):
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    hist_std = float(gray.std())
    blur     = 1.0 - min(lap_var / 400.0, 1.0)
    dirt     = 1.0 - min(hist_std / 70.0, 1.0)
    penalty  = blur * 0.6 + dirt * 0.4
    mult     = 1.0 + penalty * (QUALITY_MULT_MAX - 1.0)
    return float(mult), round(blur, 3), round(dirt, 3)


def decide(sess: ort.InferenceSession, img_bgr: np.ndarray, use_tta: bool):
    prob = predict_tta(sess, img_bgr) if use_tta else predict_single(sess, img_bgr)

    hard_r, soft_r, regional_r, max_reg, hard_mask = compute_scores(prob)
    quality_mult, blur, dirt = compute_quality_multiplier(img_bgr)

    norm_hard     = min(hard_r     / HARD_NORM,      1.0)
    norm_soft     = min(soft_r     / SOFT_NORM,      1.0)
    norm_regional = min(regional_r / REGIONAL_NORM,  1.0)

    raw_score   = norm_hard * W_HARD + norm_soft * W_SOFT + norm_regional * W_REGIONAL
    final_score = raw_score * quality_mult
    is_broken   = final_score > THRESHOLD

    info = {
        "final":    round(final_score, 4),
        "raw":      round(raw_score, 4),
        "hard":     round(norm_hard, 4),
        "soft":     round(norm_soft, 4),
        "regional": round(norm_regional, 4),
        "q_mult":   round(quality_mult, 3),
        "blur":     blur,
        "dirt":     dirt,
        "hard_r":   round(hard_r * 100, 4),
        "soft_r":   round(soft_r * 100, 4),
        "reg_r":    round(regional_r * 100, 4),
    }
    return is_broken, final_score, max_reg, prob, hard_mask, info


# ─── Görsel ───────────────────────────────

def make_visual(img_bgr, prob, hard_mask, max_region, gt_mask=None):
    h, w = img_bgr.shape[:2]

    heatmap = cv2.applyColorMap(
        cv2.resize((prob * 255).astype(np.uint8), (w, h)),
        cv2.COLORMAP_JET
    )

    overlay      = img_bgr.copy()
    hard_resized = cv2.resize(hard_mask.astype(np.uint8), (w, h),
                              interpolation=cv2.INTER_NEAREST)
    prob_resized = cv2.resize(prob, (w, h))
    soft_resized = ((prob_resized >= SOFT_LOW) & (prob_resized < HARD_THR)).astype(np.uint8)

    m = soft_resized == 1
    overlay[m] = (overlay[m] * 0.5 + np.array([0, 140, 255]) * 0.5).astype(np.uint8)

    if gt_mask is not None:
        gt_r = cv2.resize(gt_mask.astype(np.uint8), (w, h),
                          interpolation=cv2.INTER_NEAREST)
        overlay[gt_r == 1] = (
            overlay[gt_r == 1] * 0.4 + np.array([0, 200, 0]) * 0.6
        ).astype(np.uint8)
        m = (hard_resized == 1) & (gt_r == 1)
        overlay[m] = (overlay[m] * 0.4 + np.array([0, 200, 200]) * 0.6).astype(np.uint8)
        m = (hard_resized == 1) & (gt_r == 0)
        overlay[m] = (overlay[m] * 0.4 + np.array([0, 0, 220]) * 0.6).astype(np.uint8)
    else:
        m = hard_resized == 1
        overlay[m] = (overlay[m] * 0.4 + np.array([0, 0, 220]) * 0.6).astype(np.uint8)

    if max_region is not None:
        mh, mw = hard_mask.shape
        sy1, sy2, sx1, sx2 = max_region
        ry1 = int(sy1 / mh * h); ry2 = int(sy2 / mh * h)
        rx1 = int(sx1 / mw * w); rx2 = int(sx2 / mw * w)
        cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)

    return np.hstack([img_bgr, heatmap, overlay])


def put_labels(img, lines, color):
    for i, text in enumerate(lines):
        y = 20 + i * 21
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3)
        cv2.putText(img, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color,     1)


def draw_cm(tp, fp, fn, tn, use_tta):
    total     = tp + fp + fn + tn
    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    accuracy  = (tp + tn) / (total + 1e-8) * 100

    cw, ch = 260, 180
    hh, fh, lw = 120, 160, 160
    W = lw + cw * 2
    H = hh + lw + ch * 2 + fh
    img = np.full((H, W, 3), 245, dtype=np.uint8)

    C_G=(198,239,206); C_R=(255,199,206)
    C_H=(68,114,196);  C_T=(30,30,30); C_W=(255,255,255)
    f=cv2.FONT_HERSHEY_SIMPLEX; fb=cv2.FONT_HERSHEY_DUPLEX

    tta = "TTA=ON" if use_tta else "TTA=OFF"
    cv2.rectangle(img,(0,0),(W,hh),C_H,-1)
    cv2.putText(img,f"2-Stage ONNX — RESNET34  [{tta}]",(15,30),fb,0.72,C_W,2)
    cv2.putText(img,f"hard_thr={HARD_THR}  soft=[{SOFT_LOW},{HARD_THR}]  grid={GRID_SIZE}x{GRID_SIZE}",(15,55),f,0.46,C_W,1)
    cv2.putText(img,f"W: hard={W_HARD} soft={W_SOFT} regional={W_REGIONAL}  q_max={QUALITY_MULT_MAX}",(15,76),f,0.46,C_W,1)
    cv2.putText(img,f"threshold={THRESHOLD}  norms: h={HARD_NORM} s={SOFT_NORM} r={REGIONAL_NORM}",(15,97),f,0.46,C_W,1)

    y0=hh
    cv2.putText(img,"Tahmin ->",(lw+10,y0+30),fb,0.6,C_H,2)
    cv2.putText(img,"KIRIK",   (lw+50,y0+65),fb,0.7,(0,120,0),2)
    cv2.putText(img,"SAGLAM",  (lw+cw+30,y0+65),fb,0.7,(180,0,0),2)

    for ci,ch_ in enumerate("KIRIK"):
        cv2.putText(img,ch_,(55,hh+lw+ci*28-60),fb,0.65,(0,120,0),2)
    for ci,ch_ in enumerate("SAGLAM"):
        cv2.putText(img,ch_,(55,hh+lw+ch+ci*28-60),fb,0.65,(180,0,0),2)

    for row,col,val,ratio,color,lbl in [
        (0,0,tp,tp/(tp+fn+1e-8),C_G,"TP"),
        (0,1,fn,fn/(tp+fn+1e-8),C_R,"FN"),
        (1,0,fp,fp/(fp+tn+1e-8),C_R,"FP"),
        (1,1,tn,tn/(fp+tn+1e-8),C_G,"TN"),
    ]:
        x1=lw+col*cw; y1=hh+lw+row*ch; x2,y2=x1+cw,y1+ch
        cv2.rectangle(img,(x1,y1),(x2,y2),color,-1)
        cv2.rectangle(img,(x1,y1),(x2,y2),(180,180,180),1)
        cv2.putText(img,lbl,(x1+10,y1+28),f,0.6,C_T,1)
        s=str(val); tw=cv2.getTextSize(s,fb,1.4,2)[0][0]
        cv2.putText(img,s,(x1+(cw-tw)//2,y1+ch//2+10),fb,1.4,C_T,2)
        p=f"{ratio*100:.1f}%"; pw=cv2.getTextSize(p,f,0.6,1)[0][0]
        cv2.putText(img,p,(x1+(cw-pw)//2,y1+ch-15),f,0.6,C_T,1)

    fy=hh+lw+ch*2+20
    cv2.line(img,(0,fy),(W,fy),(180,180,180),1)
    for i,(name,val) in enumerate([
        ("Accuracy",f"{accuracy:.2f}%"),("Precision",f"{precision:.4f}"),
        ("Recall",f"{recall:.4f}"),("F1 Score",f"{f1:.4f}"),
    ]):
        cx=i*(W//4)+(W//4)//2
        cv2.putText(img,name,(cx-50,fy+45),f,0.6,C_H,1)
        cv2.putText(img,val, (cx-40,fy+90),fb,0.85,C_T,2)

    return img


# ─── Ana test ─────────────────────────────

def run(onnx_path: Path, use_tta: bool, save_visuals: bool):
    if not onnx_path.exists():
        raise FileNotFoundError(
            f"ONNX model bulunamadı: {onnx_path}\n"
            f"Önce export_onnx.py çalıştır."
        )

    tta_tag = "TTA=ON" if use_tta else "TTA=OFF"
    print(f"\n{'='*56}")
    print(f"  RESNET34 ONNX  [{tta_tag}]  [2-STAGE]")
    print(f"  Model     : {onnx_path}")
    print(f"  Threshold : {THRESHOLD}")
    print(f"{'='*56}")

    sess = build_session(onnx_path)

    if save_visuals:
        sfx    = "tta" if use_tta else "no_tta"
        vis_b  = OUTPUT_DIR / sfx / "broken"
        vis_nb = OUTPUT_DIR / sfx / "not_broken"
        vis_fn = OUTPUT_DIR / sfx / "yanlis" / "FN_kacirilan_kirik"
        vis_fp = OUTPUT_DIR / sfx / "yanlis" / "FP_yanlis_alarm"
        for d in [vis_b, vis_nb, vis_fn, vis_fp]:
            d.mkdir(parents=True, exist_ok=True)

    all_tp = all_fp = all_tn = all_fn = 0
    total_correct = total_all = 0
    wrong_fn_names = []
    wrong_fp_names = []

    for split in ["broken", "not_broken"]:
        img_dir    = DATASET_ROOT / split / "images"
        mask_dir   = DATASET_ROOT / split / "masks"
        true_label = (split == "broken")
        vis_dir    = (vis_b if split == "broken" else vis_nb) if save_visuals else None

        if not img_dir.exists():
            continue

        files = (list(img_dir.glob("*.jpg")) +
                 list(img_dir.glob("*.jpeg")) +
                 list(img_dir.glob("*.png")))

        tp = fp = tn = fn = 0

        for img_path in tqdm(files, desc=f"  {split:12s}"):
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue

            gt_mask = None
            if mask_dir.exists():
                mp = mask_dir / (img_path.stem + ".png")
                if mp.exists():
                    m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                    if m is not None:
                        gt_mask = (m > 127).astype(np.uint8)

            is_broken, final_score, max_reg, prob, hard_mask, info = \
                decide(sess, img_bgr, use_tta)

            if true_label and is_broken:       tp += 1; dec = "TP"
            elif true_label and not is_broken: fn += 1; dec = "FN"
            elif not true_label and is_broken: fp += 1; dec = "FP"
            else:                              tn += 1; dec = "TN"

            if dec in ("FN", "FP"):
                print(f"  [{dec}] {img_path.name:40s}  "
                      f"final:{info['final']:.4f}  hard:{info['hard']:.3f}  "
                      f"soft:{info['soft']:.3f}  reg:{info['regional']:.3f}  "
                      f"q:{info['q_mult']:.2f}x")
                if dec == "FN":
                    wrong_fn_names.append((img_path.stem, info["hard_r"]))
                else:
                    wrong_fp_names.append((img_path.stem, info["hard_r"]))

            if save_visuals:
                status = "KIRIK" if is_broken else "SAGLAM"
                color  = (0, 0, 255) if is_broken else (0, 200, 0)
                vis    = make_visual(img_bgr, prob, hard_mask, max_reg, gt_mask)
                put_labels(vis, [
                    f"[{dec}] {status}  final:{info['final']}  (thr:{THRESHOLD})",
                    f"hard:{info['hard']:.3f}  soft:{info['soft']:.3f}  reg:{info['regional']:.3f}",
                    f"hard_r:{info['hard_r']:.4f}%  soft_r:{info['soft_r']:.4f}%  reg_r:{info['reg_r']:.4f}%",
                    f"q_mult:{info['q_mult']}x  blur:{info['blur']}  dirt:{info['dirt']}",
                ], color)
                out = img_path.stem + ".jpg"
                cv2.imwrite(str(vis_dir / out), vis)
                if dec == "FN": cv2.imwrite(str(vis_fn / out), vis)
                if dec == "FP": cv2.imwrite(str(vis_fp / out), vis)

        correct = tp + tn
        total   = tp + fp + tn + fn
        acc     = correct / total * 100 if total else 0
        all_tp += tp; all_fp += fp; all_tn += tn; all_fn += fn
        total_correct += correct; total_all += total

        print(f"\n  [{split}]")
        print(f"    Toplam : {total}  |  Doğru : {correct}  ({acc:.1f}%)")
        if split == "broken":
            print(f"    TP: {tp}  FN: {fn}  ← kaçırılan kırıklar")
        else:
            print(f"    TN: {tn}  FP: {fp}  ← yanlış alarm")

    overall   = total_correct / total_all * 100 if total_all else 0
    precision = all_tp / (all_tp + all_fp + 1e-8)
    recall    = all_tp / (all_tp + all_fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)

    print(f"\n  {'─'*44}")
    print(f"  GENEL DOĞRULUK : {total_correct}/{total_all}  →  {overall:.1f}%")
    print(f"  Precision : {precision:.4f}  |  Recall : {recall:.4f}  |  F1 : {f1:.4f}")
    print(f"  {'─'*44}")

    if wrong_fn_names:
        print(f"\n  ❌ FN — Kaçırılan kırıklar ({len(wrong_fn_names)} adet):")
        for name, ratio in wrong_fn_names:
            print(f"       {name}  (hard_r: {ratio:.4f}%)")
    else:
        print(f"\n  ✅ FN yok — tüm kırıklar yakalandı.")

    if wrong_fp_names:
        print(f"\n  ⚠️  FP — Yanlış alarmlar ({len(wrong_fp_names)} adet):")
        for name, ratio in wrong_fp_names:
            print(f"       {name}  (hard_r: {ratio:.4f}%)")
    else:
        print(f"  ✅ FP yok — hiç yanlış alarm verilmedi.")

    sfx    = "tta" if use_tta else "no_tta"
    cm_dir = OUTPUT_DIR / sfx
    cm_dir.mkdir(parents=True, exist_ok=True)
    cm_img = draw_cm(all_tp, all_fp, all_fn, all_tn, use_tta)
    cm_path = cm_dir / "confusion_matrix.png"
    cv2.imwrite(str(cm_path), cm_img)
    print(f"\n  📊 {cm_path}")
    if save_visuals:
        print(f"  🖼️  {OUTPUT_DIR / sfx}")
        print(f"  ❌ FN → {OUTPUT_DIR / sfx / 'yanlis' / 'FN_kacirilan_kirik'}")
        print(f"  ❌ FP → {OUTPUT_DIR / sfx / 'yanlis' / 'FP_yanlis_alarm'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      type=Path, default=DEFAULT_ONNX,
                        help="ONNX model dosyası (.onnx)")
    parser.add_argument("--no-tta",     action="store_true")
    parser.add_argument("--no-visuals", action="store_true")
    args = parser.parse_args()
    run(args.model, use_tta=not args.no_tta, save_visuals=not args.no_visuals)