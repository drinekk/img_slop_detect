from __future__ import annotations

import inspect
import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
CKPT_PATH = BASE_DIR / "weights" / "best_model.pt"
FP32_ONNX = BASE_DIR / "weights" / "best_model_fp32.onnx"
INT8_ONNX = BASE_DIR / "weights" / "best_model_int8.onnx"
META_JSON = BASE_DIR / "weights" / "model_meta.json"

TEST_IMAGES = [
    ("whiteboard (real)", r"C:\Users\daniil\.gemini\antigravity\brain\3e1fb0e0-5119-4781-9971-dc4e0d12aac4\.user_uploaded\media_1798715284886_b2bd1233.jpg"),
    ("3d_ribbon (ai/gfx)", r"C:\Users\daniil\.gemini\antigravity\brain\3e1fb0e0-5119-4781-9971-dc4e0d12aac4\.user_uploaded\media_1798728045056_c9b34da4.jpg"),
    ("studio_man (ai/retouch)", r"C:\Users\daniil\.gemini\antigravity\brain\3e1fb0e0-5119-4781-9971-dc4e0d12aac4\.user_uploaded\media_1798728047113_255c8ee3.webp"),
]


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def preprocess_numpy(img_path: Path, img_size: int, mean: tuple[float, ...], std: tuple[float, ...]) -> np.ndarray:
    img = Image.open(img_path).convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


def main() -> None:
    print(f"Loading PyTorch checkpoint: {CKPT_PATH}")
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model_name = ckpt["model_name"]
    img_size = int(ckpt["img_size"])
    mean = tuple(float(x) for x in ckpt.get("mean", (0.5, 0.5, 0.5)))
    std = tuple(float(x) for x in ckpt.get("std", (0.5, 0.5, 0.5)))
    threshold = float(ckpt.get("threshold", 0.5))

    meta = {
        "model_name": model_name,
        "img_size": img_size,
        "mean": list(mean),
        "std": list(std),
        "threshold": threshold,
        "val_metrics": ckpt.get("val_metrics", {}),
        "test_metrics": ckpt.get("test_metrics", {}),
        "class_names": ckpt.get("class_names", ["real", "ai"]),
    }
    META_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {META_JSON}")

    model = timm.create_model(model_name, pretrained=False, num_classes=1)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    export_kwargs = dict(
        opset_version=17,
        input_names=["input"],
        output_names=["logit"],
        dynamic_axes={"input": {0: "batch"}, "logit": {0: "batch"}},
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    print(f"Exporting FP32 ONNX -> {FP32_ONNX}")
    torch.onnx.export(model, dummy, str(FP32_ONNX), **export_kwargs)
    fp32_mb = FP32_ONNX.stat().st_size / (1024 * 1024)
    print(f"FP32 ONNX size: {fp32_mb:.1f} MB")

    print(f"Quantizing dynamically to INT8 (QUInt8, MatMul/Gemm) -> {INT8_ONNX}")
    quantize_dynamic(
        model_input=str(FP32_ONNX),
        model_output=str(INT8_ONNX),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    int8_mb = INT8_ONNX.stat().st_size / (1024 * 1024)
    print(f"INT8 ONNX size: {int8_mb:.1f} MB")

    # Compare FP32 PyTorch vs INT8 ONNX on real sample images
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.enable_mem_pattern = True
    ort_sess = ort.InferenceSession(str(INT8_ONNX), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    print("\n=== COMPARISON: FP32 PyTorch vs INT8 ONNX (threshold=%.3f) ===" % threshold)
    print(f"{'Image':<25} {'PT P(AI)':>10} {'PT ms':>8} {'ORT P(AI)':>10} {'ORT ms':>8} {'Diff':>8} {'Match':>7}")
    for label, path_str in TEST_IMAGES:
        p = Path(path_str)
        if not p.exists():
            print(f"{label:<25} MISSING")
            continue
        x_np = preprocess_numpy(p, img_size, mean, std)
        x_t = torch.from_numpy(x_np)

        t0 = time.perf_counter()
        with torch.no_grad():
            pt_logit = float(model(x_t).squeeze().item())
        pt_ms = (time.perf_counter() - t0) * 1000.0
        pt_prob = sigmoid(pt_logit)

        t1 = time.perf_counter()
        ort_out = ort_sess.run(["logit"], {"input": x_np})[0]
        ort_ms = (time.perf_counter() - t1) * 1000.0
        ort_prob = sigmoid(float(np.asarray(ort_out).reshape(-1)[0]))

        diff = ort_prob - pt_prob
        match = (pt_prob >= threshold) == (ort_prob >= threshold)
        print(f"{label:<25} {pt_prob:10.4f} {pt_ms:8.1f} {ort_prob:10.4f} {ort_ms:8.1f} {diff:+8.4f} {'OK' if match else 'FLIP':>7}")

    # Clean up temporary FP32 ONNX (and optional external data)
    FP32_ONNX.unlink(missing_ok=True)
    extra = FP32_ONNX.with_suffix(".onnx.data")
    if extra.exists():
        extra.unlink(missing_ok=True)
    print(f"\nCleaned up temporary FP32 ONNX. Kept {INT8_ONNX.name} ({int8_mb:.1f} MB) and {META_JSON.name}.")


if __name__ == "__main__":
    main()
