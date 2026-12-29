"""Unit tests for calibration, selective prediction, ensemble gate, and PanDerm audit."""

from __future__ import annotations

import numpy as np

from dermoscopy.evaluation.calibration import evaluate_calibration, fit_temperature
from dermoscopy.evaluation.selective import (
    predictive_entropy,
    select_referral_threshold_on_val,
)
from dermoscopy.evaluation.slices import compute_slice_analysis
from dermoscopy.models.panderm_probe import check_panderm_readiness
from dermoscopy.training.ensemble import evaluate_ensemble_significance


def test_temperature_scaling_improves_overconfident_nll() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, size=120)
    # Overconfident logits with occasional errors.
    logits = rng.normal(0.0, 1.0, size=(120, 3))
    logits[np.arange(120), y] += 2.2
    logits *= 5.0  # artificially overconfident

    temp = fit_temperature(logits, y)
    assert temp > 1.5
    report = evaluate_calibration(logits, y, temperature=temp, n_bins=10)
    assert report["after"]["nll"] < report["before"]["nll"]


def test_selective_prediction_meets_target_sensitivity_on_val() -> None:
    y = np.array([4, 4, 4, 5, 5, 5, 5, 0, 1, 2])
    probs = np.full((10, 7), 0.05)
    probs[np.arange(10), [4, 5, 5, 5, 5, 5, 5, 0, 1, 2]] = 0.70
    ent = predictive_entropy(probs)
    res = select_referral_threshold_on_val(y, probs, ent, positive_idx=4, target_sensitivity=0.9)
    assert res["val_melanoma_sensitivity"] >= 0.9


def test_ensemble_gate_rejects_identical_models() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 7, size=70)
    probs = rng.dirichlet(np.ones(7), size=70)
    groups = np.repeat(np.arange(35), 2)
    res = evaluate_ensemble_significance(y, probs, probs, groups, n_bootstrap=100, seed=42)
    assert res["keep_ensemble"] is False


def test_slice_analysis_disclaims_skin_tone() -> None:
    import pandas as pd

    df = pd.DataFrame(
        {
            "sex": ["male"] * 6 + ["female"] * 6,
            "age": [25, 35, 55, 75, 45, 65] * 2,
            "localization": ["back"] * 12,
            "dx_type": ["histo"] * 12,
        }
    )
    y = np.array([0, 1, 2, 3, 4, 5] * 2)
    probs = np.eye(7)[y]
    res = compute_slice_analysis(df, y, probs, ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"])
    assert res["skin_tone_fairness_claim"] == "NOT_MADE"
    assert res["slices"]["sex"]["male"]["n_samples"] == 6


def test_panderm_readiness_documents_license_and_overlap() -> None:
    info = check_panderm_readiness(None)
    assert info["status"] == "SKIPPED_WEIGHTS_NOT_PROVIDED"
    assert "CC-BY-NC" in info["license"]
    assert "OVERLAP" in info["overlap_status"]
