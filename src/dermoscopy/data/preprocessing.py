"""Single shared preprocessing module for training and serving (prevents skew).

This module deliberately works with NumPy + Pillow only (no mandatory torchvision dependency)
so that training evaluation transforms, ONNX export, FastAPI serving, and Streamlit UI share
the exact same deterministic numerical path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps

from dermoscopy.constants import FORBIDDEN_FEATURES


def preprocess_image_np(
    image: Image.Image,
    image_size: int,
    mean: tuple[float, float, float] | list[float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] | list[float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Canonical deterministic RGB preprocessing returning CHW float32 array.

    Used identically during validation, held-out testing, ONNX parity verification,
    FastAPI inference, and Streamlit UI prediction.
    """
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    resized = rgb.resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    norm = (arr - mean_arr) / std_arr
    return np.transpose(norm, (2, 0, 1)).astype(np.float32)


def augment_image_pil(
    image: Image.Image,
    rng: np.random.Generator,
    horizontal_flip: bool = True,
    vertical_flip: bool = True,
    rotation_degrees: float = 20.0,
    color_jitter: float = 0.15,
) -> Image.Image:
    """Training-only stochastic augmentation applied prior to canonical preprocessing."""
    out = ImageOps.exif_transpose(image).convert("RGB")
    if horizontal_flip and rng.random() < 0.5:
        out = ImageOps.mirror(out)
    if vertical_flip and rng.random() < 0.5:
        out = ImageOps.flip(out)
    if rotation_degrees > 0:
        angle = float(rng.uniform(-rotation_degrees, rotation_degrees))
        out = out.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
    if color_jitter > 0:
        b_factor = float(rng.uniform(1.0 - color_jitter, 1.0 + color_jitter))
        c_factor = float(rng.uniform(1.0 - color_jitter, 1.0 + color_jitter))
        s_factor = float(rng.uniform(1.0 - color_jitter, 1.0 + color_jitter))
        out = ImageEnhance.Brightness(out).enhance(b_factor)
        out = ImageEnhance.Contrast(out).enhance(c_factor)
        out = ImageEnhance.Color(out).enhance(s_factor)
    return out


@dataclass
class TabularPreprocessor:
    """Leak-free tabular preprocessor fit strictly on training folds only."""

    numeric_cols: list[str] = field(default_factory=lambda: ["age"])
    categorical_cols: list[str] = field(default_factory=lambda: ["sex", "localization"])
    forbidden_cols: list[str] = field(default_factory=lambda: sorted(FORBIDDEN_FEATURES))
    num_medians_: dict[str, float] = field(default_factory=dict)
    num_means_: dict[str, float] = field(default_factory=dict)
    num_stds_: dict[str, float] = field(default_factory=dict)
    cat_vocab_: dict[str, list[str]] = field(default_factory=dict)
    is_fitted: bool = False

    def _guard_forbidden(self) -> None:
        forbidden = set(self.forbidden_cols) | set(FORBIDDEN_FEATURES)
        overlap = sorted((set(self.numeric_cols) | set(self.categorical_cols)) & forbidden)
        if overlap:
            raise ValueError(f"Forbidden feature(s) in tabular preprocessor: {overlap}")

    @property
    def output_dim(self) -> int:
        return len(self.numeric_cols) + sum(len(v) + 1 for v in self.cat_vocab_.values())

    def fit(self, train_df: pd.DataFrame) -> TabularPreprocessor:
        """Fit imputation medians, scaling stats, and category vocab on train_df only."""
        self._guard_forbidden()
        self.num_medians_.clear()
        self.num_means_.clear()
        self.num_stds_.clear()
        self.cat_vocab_.clear()

        for col in self.numeric_cols:
            series = pd.to_numeric(train_df[col], errors="coerce") if col in train_df.columns else pd.Series(dtype=float)
            median = float(series.median()) if series.notna().any() else 0.0
            filled = series.fillna(median)
            mean = float(filled.mean()) if len(filled) else 0.0
            std = float(filled.std(ddof=0)) if len(filled) else 1.0
            self.num_medians_[col] = median
            self.num_means_[col] = mean
            self.num_stds_[col] = std if std > 1e-6 else 1.0

        for col in self.categorical_cols:
            if col in train_df.columns:
                vals = sorted(
                    train_df[col].fillna("unknown").astype(str).str.strip().str.lower().unique().tolist()
                )
            else:
                vals = ["unknown"]
            self.cat_vocab_[col] = vals

        self.is_fitted = True
        return self

    def transform_row(self, row: dict[str, Any]) -> np.ndarray:
        """Transform a single metadata record (serving path)."""
        if not self.is_fitted:
            raise RuntimeError("TabularPreprocessor must be fitted before transform.")
        self._guard_forbidden()
        feats: list[float] = []
        for col in self.numeric_cols:
            raw = row.get(col)
            try:
                val = float(raw) if raw is not None and raw != "" else float("nan")
            except (TypeError, ValueError):
                val = float("nan")
            if np.isnan(val):
                val = self.num_medians_[col]
            feats.append((val - self.num_means_[col]) / self.num_stds_[col])

        for col in self.categorical_cols:
            vocab = self.cat_vocab_[col]
            raw_cat = row.get(col)
            norm_cat = "unknown" if raw_cat is None or pd.isna(raw_cat) else str(raw_cat).strip().lower()
            one_hot = [0.0] * (len(vocab) + 1)
            if norm_cat in vocab:
                one_hot[vocab.index(norm_cat)] = 1.0
            else:
                one_hot[-1] = 1.0  # unseen/OOV bucket
            feats.extend(one_hot)
        return np.asarray(feats, dtype=np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform a DataFrame using training-fitted statistics."""
        if not self.is_fitted:
            raise RuntimeError("TabularPreprocessor must be fitted before transform.")
        rows = [
            self.transform_row({c: df.iloc[i][c] if c in df.columns else None for c in self.numeric_cols + self.categorical_cols})
            for i in range(len(df))
        ]
        if not rows:
            return np.zeros((0, self.output_dim), dtype=np.float32)
        return np.stack(rows, axis=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "numeric_cols": self.numeric_cols,
            "categorical_cols": self.categorical_cols,
            "forbidden_cols": self.forbidden_cols,
            "num_medians_": self.num_medians_,
            "num_means_": self.num_means_,
            "num_stds_": self.num_stds_,
            "cat_vocab_": self.cat_vocab_,
            "is_fitted": self.is_fitted,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TabularPreprocessor:
        return cls(
            numeric_cols=list(data["numeric_cols"]),
            categorical_cols=list(data["categorical_cols"]),
            forbidden_cols=list(data.get("forbidden_cols", sorted(FORBIDDEN_FEATURES))),
            num_medians_={k: float(v) for k, v in data["num_medians_"].items()},
            num_means_={k: float(v) for k, v in data["num_means_"].items()},
            num_stds_={k: float(v) for k, v in data["num_stds_"].items()},
            cat_vocab_={k: list(v) for k, v in data["cat_vocab_"].items()},
            is_fitted=bool(data["is_fitted"]),
        )
