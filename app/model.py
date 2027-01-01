from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

DEFAULT_MODEL_NAME = "vit_base_patch16_siglip_384"
DEFAULT_IMG_SIZE = 384
DEFAULT_MEAN = (0.5, 0.5, 0.5)
DEFAULT_STD = (0.5, 0.5, 0.5)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class SlopDetector:
    """Lightweight ONNX Runtime wrapper for binary Real (0) vs AI/graphics (1) detection."""

    def __init__(self, checkpoint_path: str | Path | None = None) -> None:
        base_dir = Path(__file__).resolve().parent.parent
        env_path = os.getenv("MODEL_CHECKPOINT_PATH")
        self.checkpoint_path = Path(
            checkpoint_path or env_path or base_dir / "weights" / "best_model_int8.onnx"
        )
        self.meta_path = self.checkpoint_path.parent / "model_meta.json"
        self.session: Any = None
        self.input_name: str = "input"
        self.output_name: str = "logit"
        self.model_name: str = DEFAULT_MODEL_NAME
        self.img_size: int = DEFAULT_IMG_SIZE
        self.mean: tuple[float, float, float] = DEFAULT_MEAN
        self.std: tuple[float, float, float] = DEFAULT_STD
        self.threshold: float = 0.88
        self.val_metrics: dict[str, Any] = {}
        self.test_metrics: dict[str, Any] = {}
        self.class_names: list[str] = ["real", "ai"]
        self.is_loaded: bool = False
        self.load_error: str | None = None

    def load(self) -> bool:
        """Load quantized ONNX model and metadata using minimal RAM (no torch/timm)."""
        if not self.checkpoint_path.exists():
            self.is_loaded = False
            self.load_error = f"Файл модели не найден: {self.checkpoint_path}"
            return False

        try:
            import onnxruntime as ort

            if self.meta_path.exists():
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.model_name = str(meta.get("model_name", DEFAULT_MODEL_NAME))
                self.img_size = int(meta.get("img_size", DEFAULT_IMG_SIZE))
                self.mean = tuple(float(x) for x in meta.get("mean", DEFAULT_MEAN))
                self.std = tuple(float(x) for x in meta.get("std", DEFAULT_STD))
                self.threshold = float(meta.get("threshold", 0.88))
                self.val_metrics = meta.get("val_metrics", {}) or {}
                self.test_metrics = meta.get("test_metrics", {}) or {}
                self.class_names = meta.get("class_names", ["real", "ai"])

            threads = max(1, int(os.getenv("ORT_THREADS", "2")))
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = threads
            sess_opts.inter_op_num_threads = 1
            sess_opts.enable_mem_pattern = True

            session = ort.InferenceSession(
                str(self.checkpoint_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self.session = session
            self.input_name = session.get_inputs()[0].name
            self.output_name = session.get_outputs()[0].name
            self.is_loaded = True
            self.load_error = None
            return True
        except Exception as exc:  # pragma: no cover - defensive runtime report
            self.is_loaded = False
            self.load_error = f"Ошибка загрузки модели: {exc}"
            return False

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB").resize(
            (self.img_size, self.img_size),
            Image.Resampling.BILINEAR,
        )
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        mean_arr = np.asarray(self.mean, dtype=np.float32).reshape(1, 1, 3)
        std_arr = np.asarray(self.std, dtype=np.float32).reshape(1, 1, 3)
        arr = (arr - mean_arr) / std_arr
        arr = np.transpose(arr, (2, 0, 1))
        return np.expand_dims(arr, axis=0)

    def get_info(self) -> dict[str, Any]:
        return {
            "model_loaded": self.is_loaded,
            "model_name": self.model_name if self.is_loaded else None,
            "img_size": self.img_size if self.is_loaded else None,
            "mean": list(self.mean) if self.is_loaded else None,
            "std": list(self.std) if self.is_loaded else None,
            "threshold": round(self.threshold, 4),
            "device": "cpu (onnxruntime-int8)",
            "checkpoint_path": str(self.checkpoint_path),
            "val_metrics": self.val_metrics,
            "test_metrics": self.test_metrics,
            "error": self.load_error,
        }

    def predict(self, image: Image.Image) -> dict[str, Any]:
        if not self.is_loaded or self.session is None:
            raise RuntimeError(self.load_error or "Модель не загружена.")

        # Apply EXIF orientation so vertical smartphone photos are not fed sideways
        image = ImageOps.exif_transpose(image)
        orig_w, orig_h = image.size
        t0 = time.perf_counter()
        x = self._preprocess(image)
        output = self.session.run([self.output_name], {self.input_name: x})[0]
        logit = float(np.asarray(output).reshape(-1)[0])
        ai_prob = _sigmoid(logit)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        real_prob = 1.0 - ai_prob
        is_ai = ai_prob >= self.threshold
        verdict = "ai" if is_ai else "real"
        confidence = ai_prob if is_ai else real_prob

        return {
            "verdict": verdict,
            "verdict_label": "ИИ / графика" if is_ai else "Настоящее фото",
            "ai_probability": round(ai_prob, 6),
            "real_probability": round(real_prob, 6),
            "confidence": round(confidence, 6),
            "threshold": round(self.threshold, 4),
            "inference_ms": round(elapsed_ms, 1),
            "image_size": [orig_w, orig_h],
        }
