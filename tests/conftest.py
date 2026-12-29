"""Shared pytest fixtures generating deterministic synthetic data in tmp_path."""

from __future__ import annotations

from pathlib import Path

import pytest

from dermoscopy.config import AppConfig, load_config
from dermoscopy.data.synthetic import generate_synthetic_dataset


@pytest.fixture()
def synthetic_config(tmp_path: Path) -> AppConfig:
    syn_dir = tmp_path / "synthetic"
    generate_synthetic_dataset(
        output_dir=syn_dir,
        n_lesions=35,
        external_n_lesions=14,
        image_size=64,
        seed=42,
    )
    cfg = load_config(Path(__file__).resolve().parent.parent / "configs" / "smoke.yaml")
    cfg.data.metadata_csv = str(syn_dir / "metadata.csv")
    cfg.data.image_dir = str(syn_dir / "images")
    cfg.data.external_metadata_csv = str(syn_dir / "external_metadata.csv")
    cfg.data.external_image_dir = str(syn_dir / "external_images")
    cfg.data.manifests_dir = str(tmp_path / "manifests")
    cfg.deployment.artifacts_dir = str(tmp_path / "artifacts")
    cfg.deployment.model_dir = str(tmp_path / "artifacts" / "models")
    cfg.deployment.report_dir = str(tmp_path / "artifacts" / "reports")
    cfg.deployment.mlflow_tracking_uri = f"file:{(tmp_path / 'mlruns').as_posix()}"
    return cfg
