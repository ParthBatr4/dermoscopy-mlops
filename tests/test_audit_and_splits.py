"""Tests for dataset audit, manifest hashing, and zero-overlap lesion splits."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from dermoscopy.config import AppConfig
from dermoscopy.data.audit import run_audit
from dermoscopy.data.splits import (
    create_splits,
    make_grouped_dev_split,
    make_naive_image_split,
    verify_zero_group_overlap,
)


def test_audit_manifest_is_deterministic(synthetic_config: AppConfig) -> None:
    m1 = run_audit(synthetic_config)
    m2 = run_audit(synthetic_config)
    assert m1["manifest_hash"] == m2["manifest_hash"]
    assert m1["missing_images"] == 0
    assert m1["duplicate_image_ids"] == 0
    assert m1["skin_tone_labels_available"] is False


def test_splits_have_zero_group_overlap_and_are_idempotent(synthetic_config: AppConfig) -> None:
    run_audit(synthetic_config)
    s1 = create_splits(synthetic_config)
    assert s1["dev_test_group_overlap"] == 0

    df = pd.read_csv(Path(synthetic_config.data.manifests_dir) / "splits.csv")
    dev_lesions = set(df.loc[df["partition"] == "dev", "lesion_id"])
    test_lesions = set(df.loc[df["partition"] == "test", "lesion_id"])
    assert dev_lesions.isdisjoint(test_lesions)

    for fold in range(synthetic_config.data.n_splits):
        val_lesions = set(df.loc[(df["partition"] == "dev") & (df["fold"] == fold), "lesion_id"])
        tr_lesions = set(df.loc[(df["partition"] == "dev") & (df["fold"] != fold), "lesion_id"])
        assert val_lesions.isdisjoint(tr_lesions)
        assert val_lesions.isdisjoint(test_lesions)

    # Idempotency check: second call skips regeneration.
    s2 = create_splits(synthetic_config)
    assert s2["regenerated"] is False


def test_naive_split_creates_overlap_while_grouped_does_not(synthetic_config: AppConfig) -> None:
    run_audit(synthetic_config)
    create_splits(synthetic_config)
    df = pd.read_csv(Path(synthetic_config.data.manifests_dir) / "splits.csv")
    dev = df.loc[df["partition"] == "dev"].reset_index(drop=True)

    tr_n, va_n = make_naive_image_split(dev, "dx", val_size=0.25, seed=42)
    naive_overlap = set(dev.iloc[tr_n]["lesion_id"]) & set(dev.iloc[va_n]["lesion_id"])
    assert len(naive_overlap) > 0

    tr_g, va_g = make_grouped_dev_split(dev, "dx", "lesion_id", n_splits=5, seed=42)
    verify_zero_group_overlap(dev.iloc[tr_g]["lesion_id"], dev.iloc[va_g]["lesion_id"])


def test_verify_zero_group_overlap_raises_on_leak() -> None:
    with pytest.raises(ValueError, match="Group leakage detected"):
        verify_zero_group_overlap(pd.Series(["L1", "L2"]), pd.Series(["L2", "L3"]))
