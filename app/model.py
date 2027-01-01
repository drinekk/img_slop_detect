from __future__ import annotations

import gc
import os
import time
from pathlib import Path
from typing import Any

from PIL import Image

DEFAULT_MODEL_NAME = "convnext_small.fb_in22k_ft_in1k_384"
DEFAULT_IMG_SIZE = 384
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SlopDetector:
    """Wrapper around a binary timm classifier trained to distinguish Real (0) vs AI (1) images."""

    def __init__(self, checkpoint_path: str | Path | None = None) -> None:
        base_dir = Path(__file__).resolve().parent.parent
        env_path = os.getenv("MODEL_CHECKPOINT_PATH")
        self.checkpoint_path = Path(checkpoint_path or env_path or base_dir / "weights" / "best_model.pt")
        self.model: Any = None
        self.device: Any = None
        self.transform: Any = None
        self.model_name: str = DEFAULT_MODEL_NAME
        self.img_size: int = DEFAULT_IMG_SIZE
        self.mean: tuple[float, float, float] = IMAGENET_MEAN
        self.std: tuple[float, float, float] = IMAGENET_STD
        self.threshold: float = 0.5
        self.val_metrics: dict[str, Any] = {}
        self.test_metrics: dict[str, Any] = {}
        self.class_names: list[str] = ["real", "ai"]
        self.is_loaded: bool = False
        self.load_error: str | None = None

    def load(self) -> bool:
        """Load checkpoint if present. Lazy-imports torch/timm so the UI can run without weights."""
        if not self.checkpoint_path.exists() and os.getenv("MODEL_URL"):
            from download_weights import download_if_needed

            download_if_needed(self.checkpoint_path)

        if not self.checkpoint_path.exists():
            self.is_loaded = False
            self.load_error = (
                f"Файл весов не найден: {self.checkpoint_path}. "
                "Обучите модель в Google Colab и поместите best_model.pt в папку weights/."
            )
            return False

        try:
            import timm
            import torch
            from torchvision import transforms

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(self.checkpoint_path, map_location=device, weights_only=False)

            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                model_name = ckpt.get("model_name", DEFAULT_MODEL_NAME)
                img_size = int(ckpt.get("img_size", DEFAULT_IMG_SIZE))
                mean = tuple(float(x) for x in ckpt.get("mean", IMAGENET_MEAN))
                std = tuple(float(x) for x in ckpt.get("std", IMAGENET_STD))
                threshold = float(ckpt.get("threshold", 0.5))
                val_metrics = ckpt.get("val_metrics", {}) or {}
                test_metrics = ckpt.get("test_metrics", {}) or {}
                class_names = ckpt.get("class_names", ["real", "ai"])
                state_dict = ckpt["state_dict"]
            else:
                model_name = DEFAULT_MODEL_NAME
                img_size = DEFAULT_IMG_SIZE
                mean = IMAGENET_MEAN
                std = IMAGENET_STD
                threshold = 0.5
                val_metrics = {}
                test_metrics = {}
                class_names = ["real", "ai"]
                state_dict = ckpt

            model = timm.create_model(model_name, pretrained=False, num_classes=1)
            model.load_state_dict(state_dict)
            del ckpt, state_dict
            gc.collect()
            model.to(device)
            model.eval()

            self.model = model
            self.device = device
            self.model_name = model_name
            self.img_size = img_size
            self.mean = mean
            self.std = std
            self.threshold = threshold
            self.val_metrics = val_metrics
            self.test_metrics = test_metrics
            self.class_names = class_names
            self.transform = transforms.Compose(
                [
                    transforms.Resize((img_size, img_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=mean, std=std),
                ]
            )
            self.is_loaded = True
            self.load_error = None
            return True
        except Exception as exc:  # pragma: no cover - defensive runtime report
            self.is_loaded = False
            self.load_error = f"Ошибка загрузки модели: {exc}"
            return False

    def get_info(self) -> dict[str, Any]:
        return {
            "model_loaded": self.is_loaded,
            "model_name": self.model_name if self.is_loaded else None,
            "img_size": self.img_size if self.is_loaded else None,
            "mean": list(self.mean) if self.is_loaded else None,
            "std": list(self.std) if self.is_loaded else None,
            "threshold": round(self.threshold, 4),
            "device": str(self.device) if self.device is not None else None,
            "checkpoint_path": str(self.checkpoint_path),
            "val_metrics": self.val_metrics,
            "test_metrics": self.test_metrics,
            "error": self.load_error,
        }

    def predict(self, image: Image.Image) -> dict[str, Any]:
        if not self.is_loaded or self.model is None or self.transform is None:
            raise RuntimeError(self.load_error or "Модель не загружена.")

        import torch

        rgb = image.convert("RGB")
        orig_w, orig_h = rgb.size

        t0 = time.perf_counter()
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logit = self.model(tensor).squeeze()
            ai_prob = float(torch.sigmoid(logit).item())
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
