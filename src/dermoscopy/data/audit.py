
"""Dataset audit stage: schema checks, missingness, duplicates, group stats, manifest hash."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from dermoscopy.config import AppConfig
from dermoscopy.constants import IMAGE_EXTENSIONS
from dermoscopy.logging_utils import get_logger, sha256_dict, sha256_file, write_json

logger = get_logger(__name__)


def resolve_image_path(image_dir: Path, image_id: str) -> Path | None:
    """Resolve an image ID, rejecting ambiguous matches."""
    search_dirs = [image_dir]

    if image_dir.is_dir():
        search_dirs.extend(
            sorted(path for path in image_dir.iterdir() if path.is_dir())
        )

    matches = []
    for directory in search_dirs:
        for ext in IMAGE_EXTENSIONS:
            candidate = directory / f"{image_id}{ext}"
            if candidate.is_file():
                matches.append(candidate)

    if len(matches) > 1:
        locations = [str(path.relative_to(image_dir)) for path in matches]
        raise ValueError(
            f"Ambiguous image ID '{image_id}': matches {locations}"
        )

    return matches[0] if matches else None


def run_audit(config: AppConfig) -> dict[str, Any]:
    """Audit raw metadata and images, saving an immutable JSON manifest."""
    meta_path = Path(config.data.metadata_csv)
    image_dir = Path(config.data.image_dir)

    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata CSV not found: {meta_path}. Run synthetic generation or place raw data."
        )

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    df = pd.read_csv(meta_path)

    required_cols = {
        config.data.group_col,
        config.data.image_id_col,
        config.data.target_col,
    }

    missing_cols = sorted(required_cols - set(df.columns))

    if missing_cols:
        raise ValueError(f"Metadata CSV missing required columns: {missing_cols}")

    image_paths: list[str] = []
    missing_images = 0

    for raw_image_id in df[config.data.image_id_col]:
        if pd.isna(raw_image_id) or not str(raw_image_id).strip():
            missing_images += 1
            continue

        resolved = resolve_image_path(image_dir, str(raw_image_id).strip())

        if resolved is None:
            missing_images += 1
        else:
            image_paths.append(resolved.relative_to(image_dir).as_posix())

    dup_image_ids = int(df[config.data.image_id_col].duplicated().sum())

    n_lesions = int(df[config.data.group_col].nunique(dropna=False))

    lesion_counts = df.groupby(config.data.group_col)[
        config.data.image_id_col
    ].count()

    multi_image_lesions = int((lesion_counts > 1).sum())

    # Check if any lesion_id spans multiple conflicting labels.
    label_conflicts = int(
        (
            df.groupby(config.data.group_col)[config.data.target_col].nunique()
            > 1
        ).sum()
    )

    class_counts = df[config.data.target_col].value_counts().sort_index().to_dict()

    missing_by_col = {
        col: int(df[col].isna().sum())
        for col in df.columns
    }

    dx_type_counts = (
        df["dx_type"].value_counts(dropna=False).to_dict()
        if "dx_type" in df.columns
        else {}
    )

    manifest_core: dict[str, Any] = {
        "dataset_name": config.data.dataset_name,
        "is_synthetic": config.data.is_synthetic,
        "metadata_csv": str(meta_path),
        "metadata_sha256": sha256_file(meta_path),
        "n_rows": int(len(df)),
        "n_unique_lesions": n_lesions,
        "multi_image_lesions": multi_image_lesions,
        "duplicate_image_ids": dup_image_ids,
        "missing_images": missing_images,
        "lesion_label_conflicts": label_conflicts,
        "class_counts": {
            str(k): int(v) for k, v in class_counts.items()
        },
        "missing_by_column": missing_by_col,
        "dx_type_counts": {
            str(k): int(v) for k, v in dx_type_counts.items()
        },
        "forbidden_features_excluded": sorted(
            config.data.forbidden_features
        ),
        "sorted_image_names_hash": sha256_dict(
            {"files": sorted(image_paths)}
        ),
        "skin_tone_labels_available": False,
        "skin_tone_note": (
            "No reliable skin-tone labels available; fairness claims prohibited."
        ),
    }

    manifest_core["manifest_hash"] = sha256_dict(manifest_core)

    manifests_dir = Path(config.data.manifests_dir)
    out_path = manifests_dir / "audit_manifest.json"

    write_json(out_path, manifest_core)

    logger.info(
        "Audit complete: rows=%d lesions=%d multi_img_lesions=%d "
        "missing_imgs=%d hash=%s",
        manifest_core["n_rows"],
        manifest_core["n_unique_lesions"],
        manifest_core["multi_image_lesions"],
        manifest_core["missing_images"],
        manifest_core["manifest_hash"][:12],
    )

    return manifest_core
