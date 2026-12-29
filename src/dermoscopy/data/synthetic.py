"""Deterministic synthetic dermoscopy dataset generator for CI, smoke tests, and dev.

Synthetic images include lesion-level grouping (multiple correlated images per lesion),
realistic HAM10000-like class imbalance, missingness, metadata columns (`age`, `sex`,
`localization`, `dx_type`), and controllable shortcut artifacts (ruler ticks, ink marks,
dark hair lines, circular vignettes) so Grad-CAM shortcut audits and robustness tests
can run end-to-end without real patient data.

Results on this dataset are ALWAYS flagged as ``is_synthetic=True``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from dermoscopy.constants import HAM10000_CLASSES
from dermoscopy.logging_utils import get_logger

logger = get_logger(__name__)

_CLASS_PALETTE: dict[str, tuple[int, int, int]] = {
    "akiec": (185, 118, 108),
    "bcc": (175, 132, 128),
    "bkl": (132, 95, 72),
    "df": (162, 108, 86),
    "mel": (74, 42, 34),
    "nv": (118, 78, 56),
    "vasc": (152, 54, 72),
}

_SEX_VALUES = ("male", "female", "unknown")
_LOCALIZATIONS = ("back", "lower extremity", "trunk", "upper extremity", "abdomen", "face", "chest")
_DX_TYPES = ("histo", "follow_up", "consensus", "confocal")


def _draw_synthetic_lesion(
    rng: np.random.Generator,
    dx: str,
    lesion_base_color: tuple[int, int, int],
    image_size: int,
    domain_shift: bool = False,
) -> tuple[Image.Image, dict[str, bool]]:
    """Render one synthetic dermoscopy patch plus ground-truth artifact flags."""
    skin_r = int(rng.integers(196, 224))
    skin_g = int(rng.integers(156, 186))
    skin_b = int(rng.integers(132, 162))
    if domain_shift:
        skin_r = int(np.clip(skin_r - 18, 40, 245))
        skin_g = int(np.clip(skin_g - 14, 40, 245))
        skin_b = int(np.clip(skin_b - 6, 40, 245))

    noise = rng.normal(0.0, 5.0, size=(image_size, image_size, 3))
    bg = np.clip(np.array([skin_r, skin_g, skin_b]) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Central pigmented lesion shape modulated slightly by class.
    cx = int(image_size * rng.uniform(0.42, 0.58))
    cy = int(image_size * rng.uniform(0.42, 0.58))
    rx = int(image_size * rng.uniform(0.14, 0.27))
    ry = int(image_size * rng.uniform(0.14, 0.27))
    jitter = rng.integers(-14, 15, size=3)
    color = tuple(int(np.clip(c + j, 15, 240)) for c, j in zip(lesion_base_color, jitter, strict=True))
    draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=color)

    if dx == "mel":
        # Asymmetric dark border lobe (weakly learnable signal for smoke checks).
        lobe_color = tuple(max(10, c - 26) for c in color)
        draw.ellipse((cx - rx // 2, cy - ry, cx + rx + rx // 4, cy + ry // 3), fill=lobe_color)
    elif dx == "vasc":
        lobe_color = (min(240, color[0] + 35), max(15, color[1] - 12), max(15, color[2] - 8))
        draw.ellipse((cx - rx // 2, cy - ry // 2, cx + rx // 2, cy + ry // 2), fill=lobe_color)

    artifacts = {
        "has_ruler": False,
        "has_ink": False,
        "has_hair": False,
        "has_vignette": False,
    }

    # Inject occasional shortcut artifacts (biased slightly toward mel/bcc for audit testing).
    mel_boost = 0.22 if dx in {"mel", "bcc"} else 0.0
    if rng.random() < 0.14 + mel_boost:
        artifacts["has_ruler"] = True
        y_line = int(image_size * 0.88)
        for x_tick in range(6, image_size - 6, max(6, image_size // 12)):
            draw.line((x_tick, y_line, x_tick, image_size - 2), fill=(25, 25, 25), width=1)
    if rng.random() < 0.12 + mel_boost:
        artifacts["has_ink"] = True
        draw.ellipse((4, 4, max(10, image_size // 8), max(10, image_size // 8)), fill=(20, 40, 180))
    if rng.random() < 0.22:
        artifacts["has_hair"] = True
        x0 = int(rng.integers(0, image_size))
        x1 = int(rng.integers(0, image_size))
        draw.line((x0, 0, x1, image_size - 1), fill=(35, 28, 24), width=1)
    if rng.random() < 0.20:
        artifacts["has_vignette"] = True
        arr = np.asarray(img, dtype=np.float32)
        yy, xx = np.ogrid[:image_size, :image_size]
        dist = np.sqrt(((xx - image_size / 2) / (image_size / 2)) ** 2 + ((yy - image_size / 2) / (image_size / 2)) ** 2)
        mask = np.clip(1.0 - 0.85 * np.maximum(dist - 0.72, 0.0) / 0.45, 0.08, 1.0)[..., None]
        img = Image.fromarray(np.clip(arr * mask, 0, 255).astype(np.uint8), mode="RGB")

    return img, artifacts


def generate_synthetic_dataset(
    output_dir: str | Path = "data/synthetic",
    n_lesions: int = 105,
    external_n_lesions: int = 35,
    image_size: int = 128,
    seed: int = 42,
    classes: tuple[str, ...] = HAM10000_CLASSES,
) -> dict[str, Any]:
    """Generate idempotent synthetic internal + external dermoscopy datasets."""
    out = Path(output_dir)
    img_dir = out / "images"
    ext_dir = out / "external_images"
    meta_path = out / "metadata.csv"
    ext_meta_path = out / "external_metadata.csv"

    if meta_path.exists() and ext_meta_path.exists() and img_dir.exists() and ext_dir.exists():
        logger.info("Synthetic dataset already exists at %s; skipping regeneration.", out)
        return {
            "metadata_csv": str(meta_path),
            "image_dir": str(img_dir),
            "external_metadata_csv": str(ext_meta_path),
            "external_image_dir": str(ext_dir),
            "regenerated": False,
        }

    img_dir.mkdir(parents=True, exist_ok=True)
    ext_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def _build_split(
        target_dir: Path, count_lesions: int, prefix: str, domain_shift: bool
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        # Mild imbalance reminiscent of HAM10000 while keeping every class well-represented for CV.
        weights = np.array([0.11, 0.12, 0.14, 0.10, 0.18, 0.25, 0.10], dtype=float)
        if len(weights) != len(classes):
            weights = np.ones(len(classes), dtype=float)
        weights /= weights.sum()

        img_counter = 0
        for lesion_idx in range(count_lesions):
            # Guarantee every class appears multiple times across lesions.
            if lesion_idx < len(classes) * 5:
                dx = classes[lesion_idx % len(classes)]
            else:
                dx = str(rng.choice(classes, p=weights))

            lesion_id = f"{prefix}_LES_{lesion_idx:04d}"
            base_color = _CLASS_PALETTE.get(dx, (120, 90, 70))
            age = float(np.clip(rng.normal(52.0 if dx != "mel" else 61.0, 14.0), 15.0, 89.0))
            if rng.random() < 0.04:
                age = float("nan")
            sex = str(rng.choice(_SEX_VALUES, p=[0.48, 0.48, 0.04]))
            loc = str(rng.choice(_LOCALIZATIONS))
            dx_type = str(rng.choice(_DX_TYPES, p=[0.50, 0.30, 0.15, 0.05]))

            # 2-3 images per lesion to test grouped vs naive image-level leakage!
            n_views = int(rng.integers(2, 4))
            for view_idx in range(n_views):
                image_id = f"{prefix}_IMG_{img_counter:05d}"
                img_counter += 1
                img, artifacts = _draw_synthetic_lesion(
                    rng, dx, base_color, image_size=image_size, domain_shift=domain_shift
                )
                img.save(target_dir / f"{image_id}.jpg", format="JPEG", quality=92)
                rows.append(
                    {
                        "lesion_id": lesion_id,
                        "image_id": image_id,
                        "dx": dx,
                        "dx_type": dx_type,
                        "age": round(age, 1) if not np.isnan(age) else np.nan,
                        "sex": sex,
                        "localization": loc,
                        "view_idx": view_idx,
                        **artifacts,
                    }
                )
        return pd.DataFrame(rows)

    dev_df = _build_split(img_dir, n_lesions, prefix="SYN", domain_shift=False)
    ext_df = _build_split(ext_dir, external_n_lesions, prefix="EXT", domain_shift=True)
    dev_df.to_csv(meta_path, index=False)
    ext_df.to_csv(ext_meta_path, index=False)
    logger.info(
        "Generated synthetic dataset: dev=%d images (%d lesions), external=%d images (%d lesions)",
        len(dev_df),
        dev_df["lesion_id"].nunique(),
        len(ext_df),
        ext_df["lesion_id"].nunique(),
    )
    return {
        "metadata_csv": str(meta_path),
        "image_dir": str(img_dir),
        "external_metadata_csv": str(ext_meta_path),
        "external_image_dir": str(ext_dir),
        "regenerated": True,
    }
