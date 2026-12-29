"""End-to-end smoke test covering audit -> split -> leakage -> ablate -> train -> evaluate -> report."""

from __future__ import annotations

from pathlib import Path

import pytest

from dermoscopy.config import AppConfig


def test_end_to_end_smoke_pipeline(synthetic_config: AppConfig) -> None:
    pytest.importorskip("torch")
    from dermoscopy.cli import run_stage
    from dermoscopy.logging_utils import read_json

    for stage in ("audit", "split", "leakage", "ablate", "train", "evaluate", "report"):
        run_stage(stage, synthetic_config)

    artifacts = Path(synthetic_config.deployment.artifacts_dir)
    reports = Path(synthetic_config.deployment.report_dir)

    assert (artifacts / "leakage_results.json").exists()
    assert (artifacts / "ablation_results.json").exists()
    assert (artifacts / "evaluation_results.json").exists()
    assert (artifacts / "test_predictions.csv").exists()
    assert (reports / "EVALUATION_REPORT.md").exists()
    assert (reports / "confusion_matrix.png").exists()
    assert (reports / "reliability_diagram.png").exists()
    assert (reports / "selective_prediction.png").exists()
    assert (reports / "gradcam_gallery.png").exists()

    eval_data = read_json(artifacts / "evaluation_results.json")
    assert eval_data["is_synthetic"] is True
    assert eval_data["slices"]["skin_tone_fairness_claim"] == "NOT_MADE"
