"""Leakage experiment: naive image-level split vs lesion-grouped split across multiple seeds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dermoscopy.config import AppConfig
from dermoscopy.data.splits import make_grouped_dev_split, make_naive_image_split
from dermoscopy.logging_utils import get_logger, write_json
from dermoscopy.training.trainer import train_one_split

logger = get_logger(__name__)


def run_leakage_experiment(config: AppConfig) -> dict[str, Any]:
    """Compare naive image-level split vs grouped split on development data ONLY."""
    splits_csv = Path(config.data.manifests_dir) / "splits.csv"
    df = pd.read_csv(splits_csv)
    dev_df = df.loc[df["partition"] == "dev"].copy().reset_index(drop=True)
    if dev_df.empty:
        raise RuntimeError("Development partition is empty; cannot run leakage experiment.")

    rows: list[dict[str, Any]] = []
    for seed in config.ablation.leakage_seeds:
        tr_naive, va_naive = make_naive_image_split(
            dev_df, target_col=config.data.target_col, val_size=0.2, seed=seed
        )
        overlap = len(
            set(dev_df.iloc[tr_naive][config.data.group_col].astype(str))
            & set(dev_df.iloc[va_naive][config.data.group_col].astype(str))
        )
        naive_res = train_one_split(
            dev_df.iloc[tr_naive], dev_df.iloc[va_naive], config=config, fold=0, seed=seed
        )

        tr_grp, va_grp = make_grouped_dev_split(
            dev_df,
            target_col=config.data.target_col,
            group_col=config.data.group_col,
            n_splits=config.data.n_splits,
            seed=seed,
        )
        grp_res = train_one_split(
            dev_df.iloc[tr_grp], dev_df.iloc[va_grp], config=config, fold=0, seed=seed
        )

        row = {
            "seed": int(seed),
            "naive_val_lesion_overlap": int(overlap),
            "naive_balanced_accuracy": float(naive_res.best_val_balanced_accuracy),
            "grouped_balanced_accuracy": float(grp_res.best_val_balanced_accuracy),
            "leakage_gap": float(
                naive_res.best_val_balanced_accuracy - grp_res.best_val_balanced_accuracy
            ),
        }
        rows.append(row)
        logger.info(
            "Leakage seed=%d | overlap=%d | naive=%.4f | grouped=%.4f | gap=%+.4f",
            seed,
            overlap,
            row["naive_balanced_accuracy"],
            row["grouped_balanced_accuracy"],
            row["leakage_gap"],
        )

    gaps = [r["leakage_gap"] for r in rows]
    summary = {
        "is_synthetic": config.data.is_synthetic,
        "partition_used": "dev_only",
        "model_name": config.training.model_name,
        "n_seeds": len(rows),
        "mean_naive_balanced_accuracy": float(np.mean([r["naive_balanced_accuracy"] for r in rows])),
        "mean_grouped_balanced_accuracy": float(np.mean([r["grouped_balanced_accuracy"] for r in rows])),
        "mean_leakage_gap": float(np.mean(gaps)),
        "std_leakage_gap": float(np.std(gaps, ddof=1)) if len(gaps) > 1 else 0.0,
        "mean_overlap_lesions": float(np.mean([r["naive_val_lesion_overlap"] for r in rows])),
        "runs": rows,
    }
    out_path = Path(config.deployment.artifacts_dir) / "leakage_results.json"
    write_json(out_path, summary)
    return summary
