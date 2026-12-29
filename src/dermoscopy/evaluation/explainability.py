"""Grad-CAM audit for TP, TN, FP, FN cases and shortcut-artifact checks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dermoscopy.config import PreprocessingConfig
from dermoscopy.data.preprocessing import TabularPreprocessor, preprocess_image_np


def compute_gradcam_heatmap(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    target_class: int,
    tabular_tensor: torch.Tensor | None = None,
) -> np.ndarray:
    """Compute normalized [0, 1] Grad-CAM heatmap for a single image tensor (1, C, H, W)."""
    target_layer = getattr(model, "gradcam_target_layer", None)
    if target_layer is None:
        h, w = image_tensor.shape[-2:]
        return np.zeros((h, w), dtype=np.float32)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_mod: torch.nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out)
        if out.requires_grad:
            out.register_hook(lambda grad: gradients.append(grad))

    h1 = target_layer.register_forward_hook(fwd_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        logits = model(image_tensor, tabular_tensor)
        score = logits[0, target_class]
        score.backward()
    finally:
        h1.remove()

    if not activations or not gradients:
        h, w = image_tensor.shape[-2:]
        return np.zeros((h, w), dtype=np.float32)

    act = activations[0].detach()
    grad = gradients[0].detach()
    # Handle NCHW feature maps (CNNs) vs NHWC/token maps (Swin/ViT fallback).
    if act.ndim == 4:
        if grad.shape == act.shape and act.shape[1] >= 4 and act.shape[-1] == act.shape[-2]:
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        else:
            cam_hw = act.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
            cam = F.relu(cam_hw)
        cam = F.interpolate(cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
    else:
        cam_np = np.zeros(image_tensor.shape[-2:], dtype=np.float32)

    vmax = float(cam_np.max())
    vmin = float(cam_np.min())
    cam_np = (cam_np - vmin) / (vmax - vmin) if vmax - vmin > 1e-8 else np.zeros_like(cam_np)
    return cam_np.astype(np.float32)


def generate_gradcam_audit(
    model: torch.nn.Module,
    df: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    positive_class: str,
    image_size: int,
    preprocessing_cfg: PreprocessingConfig,
    tabular_preprocessor: TabularPreprocessor | None,
    output_dir: Path,
    device: torch.device,
    per_bucket: int = 2,
) -> dict[str, Any]:
    """Build TP/TN/FP/FN Grad-CAM gallery and border/artifact attention shortcut audit."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pos_idx = classes.index(positive_class)
    y_pred = probs.argmax(axis=1)

    buckets: dict[str, list[int]] = {"TP": [], "TN": [], "FP": [], "FN": []}
    for i in range(len(df)):
        t_pos = y_true[i] == pos_idx
        p_pos = y_pred[i] == pos_idx
        if t_pos and p_pos:
            buckets["TP"].append(i)
        elif not t_pos and not p_pos:
            buckets["TN"].append(i)
        elif not t_pos and p_pos:
            buckets["FP"].append(i)
        else:
            buckets["FN"].append(i)

    selected: list[tuple[str, int]] = []
    for b_name in ("TP", "TN", "FP", "FN"):
        for idx in buckets[b_name][:per_bucket]:
            selected.append((b_name, idx))

    border_attention_scores: list[float] = []
    artifact_summary: dict[str, dict[str, float | int]] = {}
    for col in ("has_ruler", "has_ink", "has_hair", "has_vignette"):
        if col in df.columns:
            flag = df[col].astype(bool).to_numpy()
            artifact_summary[col] = {
                "count": int(flag.sum()),
                "mel_pred_rate_with_artifact": float((y_pred[flag] == pos_idx).mean()) if flag.any() else 0.0,
                "mel_pred_rate_without_artifact": float((y_pred[~flag] == pos_idx).mean()) if (~flag).any() else 0.0,
            }

    gallery_records: list[dict[str, Any]] = []
    if selected:
        n_rows = len(selected)
        fig, axes = plt.subplots(n_rows, 2, figsize=(6.2, 2.7 * n_rows))
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)
        for r_idx, (bucket, idx) in enumerate(selected):
            row = df.iloc[idx]
            with Image.open(Path(str(row["image_path"]))) as raw:
                rgb = raw.convert("RGB").resize((image_size, image_size))
                rgb_np = np.asarray(rgb, dtype=np.float32) / 255.0
                x_np = preprocess_image_np(
                    rgb,
                    image_size=image_size,
                    mean=preprocessing_cfg.mean,
                    std=preprocessing_cfg.std,
                )
            x_t = torch.from_numpy(x_np).unsqueeze(0).to(device)
            tab_t: torch.Tensor | None = None
            if tabular_preprocessor is not None and tabular_preprocessor.is_fitted:
                tab_row = {
                    c: row[c] if c in df.columns else None
                    for c in tabular_preprocessor.numeric_cols + tabular_preprocessor.categorical_cols
                }
                tab_t = torch.from_numpy(tabular_preprocessor.transform_row(tab_row)).unsqueeze(0).to(device)
            cam = compute_gradcam_heatmap(model, x_t, int(y_pred[idx]), tab_t)
            # Shortcut check: fraction of attention energy concentrated in outer 12% border.
            margin = max(1, int(0.12 * image_size))
            border_mask = np.ones_like(cam, dtype=bool)
            border_mask[margin:-margin, margin:-margin] = False
            total_mass = float(cam.sum())
            border_share = float(cam[border_mask].sum() / total_mass) if total_mass > 1e-8 else 0.0
            border_attention_scores.append(border_share)

            axes[r_idx, 0].imshow(rgb_np)
            axes[r_idx, 0].set_title(
                f"{bucket} | {row['image_id']}\ntrue={classes[y_true[idx]]} pred={classes[y_pred[idx]]} ({probs[idx, y_pred[idx]]:.2f})",
                fontsize=8,
            )
            axes[r_idx, 0].axis("off")

            axes[r_idx, 1].imshow(rgb_np)
            axes[r_idx, 1].imshow(cam, cmap="jet", alpha=0.45)
            axes[r_idx, 1].set_title(f"Grad-CAM (border share={border_share:.2f})", fontsize=8)
            axes[r_idx, 1].axis("off")

            gallery_records.append(
                {
                    "bucket": bucket,
                    "image_id": str(row["image_id"]),
                    "true": classes[int(y_true[idx])],
                    "pred": classes[int(y_pred[idx])],
                    "confidence": float(probs[idx, y_pred[idx]]),
                    "border_attention_share": border_share,
                }
            )
        fig.tight_layout()
        gallery_path = output_dir / "gradcam_gallery.png"
        fig.savefig(gallery_path, dpi=130)
        plt.close(fig)
    else:
        gallery_path = output_dir / "gradcam_gallery.png"

    return {
        "gallery_path": str(gallery_path),
        "bucket_counts": {k: len(v) for k, v in buckets.items()},
        "mean_border_attention_share": float(np.mean(border_attention_scores)) if border_attention_scores else 0.0,
        "shortcut_artifact_rates": artifact_summary,
        "cases": gallery_records,
    }
