"""Grouped stratified splitting (zero lesion overlap) + naive image-level split helper."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit

from dermoscopy.config import AppConfig
from dermoscopy.data.audit import resolve_image_path
from dermoscopy.logging_utils import get_logger, sha256_file, write_json

logger = get_logger(__name__)


def verify_zero_group_overlap(
    train_groups: pd.Series, val_groups: pd.Series, context: str = ""
) -> None:
    """Raise ValueError if any group ID appears in both partitions."""
    overlap = set(train_groups.astype(str)) & set(val_groups.astype(str))
    if overlap:
        raise ValueError(
            f"Group leakage detected ({context}): {len(overlap)} overlapping group IDs"
        )


def make_naive_image_split(
    dev_df: pd.DataFrame, target_col: str, val_size: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Deliberately leaky image-level stratified split for the leakage experiment."""
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    idx_train, idx_val = next(splitter.split(dev_df, dev_df[target_col].astype(str)))
    return idx_train, idx_val


def make_grouped_dev_split(
    dev_df: pd.DataFrame,
    target_col: str,
    group_col: str,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Leak-free lesion-grouped stratified split returning fold 0 train/val indices."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    idx_train, idx_val = next(
        sgkf.split(dev_df, dev_df[target_col].astype(str), dev_df[group_col].astype(str))
    )
    verify_zero_group_overlap(
        dev_df.iloc[idx_train][group_col],
        dev_df.iloc[idx_val][group_col],
        context=f"grouped_dev_seed_{seed}",
    )
    return idx_train, idx_val


def create_splits(config: AppConfig, force: bool = False) -> dict[str, Any]:
    """Create immutable lesion-grouped dev/test split and StratifiedGroupKFold CV folds."""
    manifests_dir = Path(config.data.manifests_dir)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    splits_csv = manifests_dir / "splits.csv"
    summary_json = manifests_dir / "split_summary.json"

    if splits_csv.exists() and summary_json.exists() and not force:
        logger.info("Splits already exist at %s; skipping regeneration.", splits_csv)
        return {"splits_csv": str(splits_csv), "regenerated": False}

    meta_path = Path(config.data.metadata_csv)
    image_dir = Path(config.data.image_dir)
    df = pd.read_csv(meta_path)

    # Filter out rows with missing image files if any exist.
    resolved_paths: list[str] = []
    keep_mask: list[bool] = []
    for image_id in df[config.data.image_id_col].astype(str):
        resolved = resolve_image_path(image_dir, image_id)
        keep_mask.append(resolved is not None)
        resolved_paths.append(str(resolved) if resolved is not None else "")
    df = df.loc[keep_mask].copy().reset_index(drop=True)
    df["image_path"] = [p for p, ok in zip(resolved_paths, keep_mask, strict=True) if ok]

    target_col = config.data.target_col
    group_col = config.data.group_col
    seed = config.project.seed

    # Held-out test split: ~test_size by lesion group using StratifiedGroupKFold.
    n_outer = max(2, round(1.0 / config.data.test_size))
    outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    dev_idx, test_idx = next(
        outer_cv.split(df, df[target_col].astype(str), df[group_col].astype(str))
    )

    df["partition"] = "dev"
    df.loc[test_idx, "partition"] = "test"
    df["fold"] = -1

    verify_zero_group_overlap(
        df.loc[df["partition"] == "dev", group_col],
        df.loc[df["partition"] == "test", group_col],
        context="dev_vs_test",
    )

    # Inner CV folds strictly within dev partition.
    dev_positions = df.index[df["partition"] == "dev"].to_numpy()
    dev_sub = df.loc[dev_positions]
    inner_cv = StratifiedGroupKFold(
        n_splits=config.data.n_splits, shuffle=True, random_state=seed + 100
    )
    for fold, (_tr_pos, va_pos) in enumerate(
        inner_cv.split(
            dev_sub, dev_sub[target_col].astype(str), dev_sub[group_col].astype(str)
        )
    ):
        df.loc[dev_positions[va_pos], "fold"] = fold

    # Verify pairwise zero overlap across all CV folds and test.
    for fold in range(config.data.n_splits):
        val_mask = (df["partition"] == "dev") & (df["fold"] == fold)
        tr_mask = (df["partition"] == "dev") & (df["fold"] != fold)
        verify_zero_group_overlap(df.loc[tr_mask, group_col], df.loc[val_mask, group_col], f"fold_{fold}")
        verify_zero_group_overlap(df.loc[val_mask, group_col], df.loc[df["partition"] == "test", group_col], f"fold_{fold}_vs_test")

    # Sanity check unused variable avoidance for StratifiedKFold import clarity.
    _ = StratifiedKFold

    df.to_csv(splits_csv, index=False)

    summary = {
        "splits_csv": str(splits_csv),
        "splits_sha256": sha256_file(splits_csv),
        "seed": seed,
        "n_splits": config.data.n_splits,
        "n_dev_images": int((df["partition"] == "dev").sum()),
        "n_test_images": int((df["partition"] == "test").sum()),
        "n_dev_lesions": int(df.loc[df["partition"] == "dev", group_col].nunique()),
        "n_test_lesions": int(df.loc[df["partition"] == "test", group_col].nunique()),
        "dev_test_group_overlap": 0,
        "fold_image_counts": {
            str(f): int(((df["partition"] == "dev") & (df["fold"] == f)).sum())
            for f in range(config.data.n_splits)
        },
        "test_class_counts": {
            str(k): int(v) for k, v in df.loc[df["partition"] == "test", target_col].value_counts().sort_index().items()
        },
    }
    write_json(summary_json, summary)
    logger.info(
        "Created grouped splits: dev=%d imgs (%d lesions), test=%d imgs (%d lesions), overlap=0",
        summary["n_dev_images"],
        summary["n_dev_lesions"],
        summary["n_test_images"],
        summary["n_test_lesions"],
    )
    return summary
