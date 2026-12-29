"""Selective prediction: entropy, max-softmax, MC Dropout, risk-coverage, and referral."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return -np.sum(p * np.log(p), axis=1)


def max_softmax_uncertainty(probs: np.ndarray) -> np.ndarray:
    return 1.0 - probs.max(axis=1)


def risk_coverage_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    uncertainty: np.ndarray,
    n_points: int = 25,
) -> dict[str, list[float]]:
    """Sort samples most-certain -> least-certain and compute coverage vs error rate."""
    order = np.argsort(uncertainty)
    y_pred = probs.argmax(axis=1)
    errors = (y_pred[order] != y_true[order]).astype(np.float64)
    n = len(errors)
    ks = np.unique(np.linspace(max(1, n // n_points), n, n_points, dtype=int))
    coverages = [float(k / n) for k in ks]
    risks = [float(errors[:k].mean()) for k in ks]
    return {"coverage": coverages, "risk": risks}


def referral_vs_melanoma_sensitivity(
    y_true: np.ndarray,
    probs: np.ndarray,
    uncertainty: np.ndarray,
    positive_idx: int,
    thresholds: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """Trade-off curve: fraction referred to clinician vs effective melanoma capture.

    A melanoma case is treated as safely handled if either the model predicts melanoma OR
    the sample is referred for dermatologist review (uncertainty >= threshold).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = probs.argmax(axis=1)
    mel_mask = y_true == positive_idx
    if thresholds is None:
        thresholds = np.quantile(uncertainty, np.linspace(0.05, 1.0, 20))
    ref_rates: list[float] = []
    mel_sens: list[float] = []
    thresh_list: list[float] = []
    for thr in thresholds:
        referred = uncertainty >= thr
        ref_rates.append(float(referred.mean()))
        if mel_mask.any():
            captured = ((y_pred == positive_idx) | referred)[mel_mask].mean()
            mel_sens.append(float(captured))
        else:
            mel_sens.append(float("nan"))
        thresh_list.append(float(thr))
    return {
        "threshold": thresh_list,
        "referral_rate": ref_rates,
        "melanoma_sensitivity": mel_sens,
    }


def select_referral_threshold_on_val(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    val_uncertainty: np.ndarray,
    positive_idx: int,
    target_sensitivity: float = 0.90,
) -> dict[str, float]:
    """Select the HIGHEST uncertainty threshold (lowest referral rate) meeting target sensitivity."""
    curve = referral_vs_melanoma_sensitivity(
        y_val, val_probs, val_uncertainty, positive_idx=positive_idx
    )
    candidates = [
        (thr, rr, ms)
        for thr, rr, ms in zip(
            curve["threshold"], curve["referral_rate"], curve["melanoma_sensitivity"], strict=True
        )
        if not np.isnan(ms) and ms >= target_sensitivity
    ]
    if candidates:
        # Lowest referral rate (highest threshold) achieving target sensitivity.
        best_thr, best_rr, best_ms = min(candidates, key=lambda item: (item[1], -item[0]))
    else:
        best_thr = float(np.min(val_uncertainty))
        best_rr = 1.0
        best_ms = 1.0
    return {
        "threshold": float(best_thr),
        "val_referral_rate": float(best_rr),
        "val_melanoma_sensitivity": float(best_ms),
        "target_sensitivity": float(target_sensitivity),
    }


def evaluate_selective_prediction(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    positive_idx: int,
    mc_val_uncertainty: np.ndarray | None = None,
    mc_test_uncertainty: np.ndarray | None = None,
    target_sensitivity: float = 0.90,
) -> dict[str, Any]:
    """Evaluate entropy, max-softmax, and optional MC Dropout uncertainty signals."""
    signals: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "entropy": (predictive_entropy(val_probs), predictive_entropy(test_probs)),
        "max_softmax": (max_softmax_uncertainty(val_probs), max_softmax_uncertainty(test_probs)),
    }
    if mc_val_uncertainty is not None and mc_test_uncertainty is not None:
        signals["mc_dropout"] = (mc_val_uncertainty, mc_test_uncertainty)

    results: dict[str, Any] = {}
    for name, (u_val, u_test) in signals.items():
        chosen = select_referral_threshold_on_val(
            y_val, val_probs, u_val, positive_idx=positive_idx, target_sensitivity=target_sensitivity
        )
        thr = chosen["threshold"]
        referred_test = u_test >= thr
        mel_mask = y_test == positive_idx
        test_mel_sens = (
            float(((test_probs.argmax(axis=1) == positive_idx) | referred_test)[mel_mask].mean())
            if mel_mask.any()
            else float("nan")
        )
        results[name] = {
            "val_selected": chosen,
            "test_referral_rate": float(referred_test.mean()),
            "test_melanoma_sensitivity": test_mel_sens,
            "risk_coverage": risk_coverage_curve(y_test, test_probs, u_test),
            "referral_curve": referral_vs_melanoma_sensitivity(
                y_test, test_probs, u_test, positive_idx=positive_idx
            ),
        }
    return results


def plot_selective_curves(
    selective_report: dict[str, Any],
    output_path: Path,
    title_prefix: str = "",
) -> Path:
    """Plot risk-coverage and referral-rate vs melanoma sensitivity curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for name, data in selective_report.items():
        rc = data["risk_coverage"]
        axes[0].plot(rc["coverage"], rc["risk"], marker="o", markersize=3, label=name)
        ref = data["referral_curve"]
        axes[1].plot(ref["referral_rate"], ref["melanoma_sensitivity"], marker="o", markersize=3, label=name)

    axes[0].set_title("Risk-Coverage Curve")
    axes[0].set_xlabel("Coverage (retained fraction)")
    axes[0].set_ylabel("Error rate (1 - accuracy)")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].set_title("Referral Rate vs Melanoma Sensitivity")
    axes[1].set_xlabel("Referral rate")
    axes[1].set_ylabel("Effective melanoma sensitivity")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    if title_prefix:
        fig.suptitle(title_prefix, fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path
