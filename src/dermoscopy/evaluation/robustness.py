
"""Robustness stress tests (blur, brightness, colour, JPEG compression) & external validation."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
from scipy.special import softmax

from dermoscopy.config import PreprocessingConfig
from dermoscopy.data.preprocessing import TabularPreprocessor, preprocess_image_np
from dermoscopy.evaluation.metrics import compute_classification_metrics


def apply_corruption(image: Image.Image, kind: str, severity: float) -> Image.Image:
    """Apply a deterministic image corruption for robustness stress testing."""
    rgb = image.convert("RGB")
    if kind == "blur":
        return rgb.filter(ImageFilter.GaussianBlur(radius=severity))
    if kind == "brightness":
        return ImageEnhance.Brightness(rgb).enhance(severity)
    if kind == "color":
        return ImageEnhance.Color(rgb).enhance(severity)
    if kind == "jpeg":
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=max(5, int(severity)))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(f"Unknown corruption kind: {kind}")


@torch.no_grad()
def run_robustness_suite(
    model: torch.nn.Module,
    test_df: pd.DataFrame,
    classes: list[str],
    positive_class: str,
    image_size: int,
    preprocessing_cfg: PreprocessingConfig,
    tabular_preprocessor: TabularPreprocessor | None,
    temperature: float,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate corruption robustness using memory-efficient batched inference."""
    model.eval()
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_true = np.array([class_to_idx[str(dx)] for dx in test_df["dx"]], dtype=int)

    tab_array: np.ndarray | None = None
    if tabular_preprocessor is not None and tabular_preprocessor.is_fitted:
        tab_array = tabular_preprocessor.transform(test_df)

    corruptions: list[tuple[str, float, str]] = [
        ("clean", 0.0, "clean"),
        ("blur", 1.5, "gaussian_blur_r1.5"),
        ("brightness", 0.65, "brightness_0.65x"),
        ("brightness", 1.35, "brightness_1.35x"),
        ("color", 0.5, "color_0.5x"),
        ("color", 1.5, "color_1.5x"),
        ("jpeg", 25, "jpeg_q25"),
        ("jpeg", 10, "jpeg_q10"),
    ]

    batch_size = 16
    results: dict[str, Any] = {}

    raw_images = [Image.open(Path(str(p))).convert("RGB") for p in test_df["image_path"]]
    try:
        for kind, severity, label in corruptions:
            all_logits: list[np.ndarray] = []

            for start in range(0, len(raw_images), batch_size):
                batch_images = raw_images[start : start + batch_size]
                imgs = []

                for img in batch_images:
                    c_img = img if kind == "clean" else apply_corruption(img, kind, severity)
                    imgs.append(
                        preprocess_image_np(
                            c_img,
                            image_size=image_size,
                            mean=preprocessing_cfg.mean,
                            std=preprocessing_cfg.std,
                        )
                    )

                x = torch.from_numpy(np.stack(imgs, axis=0)).to(device)

                tab_batch = None
                if tab_array is not None:
                    tab_batch = torch.from_numpy(
                        tab_array[start : start + len(batch_images)]
                    ).to(device)

                logits = model(x, tab_batch)
                all_logits.append(logits.cpu().numpy())

                del x, logits, tab_batch

            logits_np = np.concatenate(all_logits, axis=0)
            probs = softmax(logits_np / max(temperature, 1e-6), axis=1)
            m = compute_classification_metrics(y_true, probs, classes, positive_class)

            results[label] = {
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"],
                "melanoma_sensitivity": m["melanoma_sensitivity"],
            }

    finally:
        for img in raw_images:
            img.close()

    return results
