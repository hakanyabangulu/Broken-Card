"""
export_onnx.py
--------------
ResNet34 UNet modelini ONNX formatına çevirir.

Kullanım:
    python export_onnx.py
    python export_onnx.py --output /başka/klasör/resnet34.onnx
    python export_onnx.py --opset 17

Çıktı:
    resnet34_best.onnx  (varsayılan olarak .pth ile aynı klasöre)
"""

import torch
import argparse
import numpy as np
from pathlib import Path

# ─── TF.resize ONNX'e dönüşmez, patch gerekiyor ─────────────────────────────
# torchvision.transforms.functional.resize içinde PIL/interp çağrıları var,
# ONNX trace sırasında bunlar statik kalır — sorun değil, ama
# F.interpolate ile override ederek daha temiz trace elde ederiz.
import torch.nn.functional as F
import torchvision.transforms.functional as TF_orig

_orig_resize = TF_orig.resize

def _onnx_safe_resize(img, size, *args, **kwargs):
    """TF.resize → F.interpolate (ONNX trace dostu)"""
    if isinstance(img, torch.Tensor):
        if img.ndim == 3:
            img = img.unsqueeze(0)
            out = F.interpolate(img, size=list(size), mode="bilinear", align_corners=False)
            return out.squeeze(0)
        return F.interpolate(img, size=list(size), mode="bilinear", align_corners=False)
    return _orig_resize(img, size, *args, **kwargs)

import torchvision.transforms.functional as TF
TF.resize = _onnx_safe_resize
# ─────────────────────────────────────────────────────────────────────────────

from model_registry import load_model, MODEL_CONFIG, DEVICE


def export(output_path: Path, opset: int, verify: bool):
    print(f"\n{'='*54}")
    print(f"  ResNet34 → ONNX  [opset {opset}]")
    print(f"  Cihaz    : {DEVICE}")
    print(f"  Çıktı    : {output_path}")
    print(f"{'='*54}")

    # ── Model yükle ──────────────────────────────────────────────
    model = load_model("resnet34")
    model.eval()

    # ── Dummy input (1 x 3 x 320 x 320) ─────────────────────────
    IMG_SIZE  = 320
    dummy_in  = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)

    # ── Warmup (trace öncesi BatchNorm istatistiklerini stabilize et) ──
    with torch.no_grad():
        _ = model(dummy_in)

    # ── ONNX export ───────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_in,
        str(output_path),
        opset_version       = opset,
        input_names         = ["input"],
        output_names        = ["output"],          # logit (sigmoid öncesi)
        dynamic_axes        = {
            "input":  {0: "batch_size"},           # batch boyutu dinamik
            "output": {0: "batch_size"},
        },
        do_constant_folding = True,
        export_params       = True,
        verbose             = False,
    )

    size_mb = output_path.stat().st_size / 1_048_576
    print(f"\n✅ ONNX kaydedildi  ({size_mb:.1f} MB)")

    # ── Doğrulama ─────────────────────────────────────────────────
    if verify:
        try:
            import onnx
            import onnxruntime as ort

            # ONNX model kontrolü
            onnx_model = onnx.load(str(output_path))
            onnx.checker.check_model(onnx_model)
            print("✅ ONNX graph doğrulaması geçti")

            # Çıktı karşılaştırması (PyTorch vs ONNX)
            with torch.no_grad():
                pt_out = torch.sigmoid(model(dummy_in)).cpu().numpy()

            sess    = ort.InferenceSession(str(output_path),
                                           providers=["CPUExecutionProvider"])
            ort_out = sess.run(["output"],
                               {"input": dummy_in.cpu().numpy()})[0]
            ort_out = 1 / (1 + np.exp(-ort_out))   # sigmoid

            max_diff = np.abs(pt_out - ort_out).max()
            mean_diff = np.abs(pt_out - ort_out).mean()
            print(f"✅ PyTorch ↔ ONNX fark  max:{max_diff:.6f}  mean:{mean_diff:.8f}")

            if max_diff < 1e-4:
                print("✅ Sayısal uyum mükemmel (< 1e-4)")
            elif max_diff < 1e-3:
                print("⚠️  Kabul edilebilir fark (< 1e-3)")
            else:
                print(f"❌ Büyük fark tespit edildi: {max_diff:.5f} — opset değiştirmeyi dene")

        except ImportError as e:
            print(f"⚠️  Doğrulama atlandı (eksik paket: {e})")

    print(f"\n  Model path : {output_path}")
    print(f"  Input      : [batch, 3, 320, 320]  float32  (ImageNet normalize)")
    print(f"  Output     : [batch, 1, 320, 320]  float32  (ham logit — sigmoid uygula)\n")


if __name__ == "__main__":
    default_out = MODEL_CONFIG["resnet34"]["weights"].parent / "resnet34_best.onnx"

    parser = argparse.ArgumentParser()
    parser.add_argument("--output",   type=Path, default=default_out)
    parser.add_argument("--opset",    type=int,  default=16)
    parser.add_argument("--no-verify", action="store_true",
                        help="Sayısal doğrulamayı atla")
    args = parser.parse_args()

    export(args.output, args.opset, verify=not args.no_verify)