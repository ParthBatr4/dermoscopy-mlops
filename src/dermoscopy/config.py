"""Typed YAML configuration-as-code loader with hierarchical overrides."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from dermoscopy.constants import (
    ALLOWED_MIME_TYPES,
    FORBIDDEN_FEATURES,
    HAM10000_CLASSES,
    MAX_UPLOAD_BYTES_DEFAULT,
    PANDERM_METADATA,
    POSITIVE_CLASS,
    RESEARCH_DISCLAIMER,
)


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = "dermoscopy-mlops"
    mode: str = "synthetic"
    seed: int = 42
    disclaimer: str = RESEARCH_DISCLAIMER


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_name: str = "synthetic_ham10000_proxy"
    is_synthetic: bool = True
    metadata_csv: str = "data/synthetic/metadata.csv"
    image_dir: str = "data/synthetic/images"
    external_metadata_csv: str = "data/synthetic/external_metadata.csv"
    external_image_dir: str = "data/synthetic/external_images"
    manifests_dir: str = "data/manifests"
    classes: list[str] = Field(default_factory=lambda: list(HAM10000_CLASSES))
    positive_class: str = POSITIVE_CLASS
    group_col: str = "lesion_id"
    image_id_col: str = "image_id"
    target_col: str = "dx"
    forbidden_features: list[str] = Field(default_factory=lambda: sorted(FORBIDDEN_FEATURES))
    tabular_numeric_cols: list[str] = Field(default_factory=lambda: ["age"])
    tabular_categorical_cols: list[str] = Field(default_factory=lambda: ["sex", "localization"])
    n_splits: int = Field(default=5, ge=2, le=10)
    test_size: float = Field(default=0.2, gt=0.05, lt=0.5)
    image_size: int = Field(default=128, ge=32, le=512)

    @model_validator(mode="after")
    def validate_no_forbidden_tabular_features(self) -> DataConfig:
        forbidden = set(self.forbidden_features) | set(FORBIDDEN_FEATURES)
        used = set(self.tabular_numeric_cols) | set(self.tabular_categorical_cols)
        overlap = sorted(used & forbidden)
        if overlap:
            raise ValueError(f"Forbidden features configured as model inputs: {overlap}")
        if self.positive_class not in self.classes:
            raise ValueError(
                f"positive_class '{self.positive_class}' not in classes {self.classes}"
            )
        return self


class PreprocessingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mean: list[float] = Field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = Field(default_factory=lambda: [0.229, 0.224, 0.225])
    use_augmentation: bool = True
    horizontal_flip: bool = True
    vertical_flip: bool = True
    rotation_degrees: float = 20.0
    color_jitter: float = 0.15


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_name: str = "resnet18"
    pretrained: bool = False
    use_multimodal: bool = False
    loss_name: str = "weighted_ce"
    focal_gamma: float = 2.0
    epochs: int = Field(default=4, ge=1)
    batch_size: int = Field(default=16, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    dropout: float = Field(default=0.2, ge=0.0, lt=0.9)
    num_workers: int = Field(default=0, ge=0)
    amp: bool = True
    selection_metric: str = "balanced_accuracy"


class AblationExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    model_name: str = "resnet18"
    loss_name: str = "weighted_ce"
    use_augmentation: bool = True
    use_multimodal: bool = False
    image_size: int = 128
    pretrained: bool = False


class AblationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    screen_folds: int = Field(default=2, ge=1)
    confirm_folds: int = Field(default=5, ge=2)
    ensemble_bootstrap_samples: int = Field(default=500, ge=50)
    leakage_seeds: list[int] = Field(default_factory=lambda: [42, 43, 44])
    experiments: list[AblationExperimentConfig] = Field(default_factory=list)


class PanDermConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checkpoint_repo: str = PANDERM_METADATA["checkpoint_repo"]
    license: str = PANDERM_METADATA["license"]
    overlap_note: str = PANDERM_METADATA["overlap_note"]
    weights_path: str | None = None


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bootstrap_samples: int = Field(default=500, ge=50)
    mc_dropout_samples: int = Field(default=8, ge=2)
    target_melanoma_sensitivity: float = Field(default=0.90, gt=0.0, le=1.0)
    calibration_bins: int = Field(default=10, ge=3, le=50)
    gradcam_per_bucket: int = Field(default=2, ge=1)


class DeploymentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    artifacts_dir: str = "artifacts"
    model_dir: str = "artifacts/models"
    report_dir: str = "artifacts/reports"
    onnx_opset: int = 17
    onnx_parity_atol: float = 1e-3
    max_upload_bytes: int = MAX_UPLOAD_BYTES_DEFAULT
    allowed_mime_types: list[str] = Field(default_factory=lambda: sorted(ALLOWED_MIME_TYPES))
    benchmark_warmup: int = 5
    benchmark_iters: int = 30
    mlflow_tracking_uri: str = "file:./mlruns"
    mlflow_experiment: str = "dermoscopy-research"


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    ablation: AblationConfig = Field(default_factory=AblationConfig)
    panderm: PanDermConfig = Field(default_factory=PanDermConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    deployment: DeploymentConfig = Field(default_factory=DeploymentConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(
    config_path: str | Path,
    base_config_path: str | Path | None = None,
) -> AppConfig:
    """Load YAML config, optionally deep-merged on top of a base YAML config."""
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    raw_override = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if base_config_path is None:
        candidate = cfg_path.parent / "base.yaml"
        if candidate.exists() and candidate.resolve() != cfg_path.resolve():
            base_config_path = candidate

    if base_config_path is not None:
        raw_base = yaml.safe_load(Path(base_config_path).read_text(encoding="utf-8")) or {}
        merged = _deep_merge(raw_base, raw_override)
    else:
        merged = raw_override

    return AppConfig.model_validate(merged)
