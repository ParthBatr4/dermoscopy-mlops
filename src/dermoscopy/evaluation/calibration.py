"""Temperature scaling calibration, ECE, Brier score, NLL, and reliability plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_nll(logits_or_probs: np.ndarray, y_true: np.ndarray, from_logits: bool = True) -> float:
    probs = softmax(logits_or_probs, axis=1) if from_logits else logits_or_probs
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(probs[np.arange(len(y_true)), y_true])))


def compute_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    n_classes = probs.shape[1]
    one_hot = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(
    probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict[str, float]]]:
    """Compute top-confidence Expected Calibration Error and bin statistics."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correctness = (predictions == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins: list[dict[str, float]] = []
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        count = int(mask.sum())
        if count > 0:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(correctness[mask].mean())
            ece += (count / n) * abs(avg_acc - avg_conf)
            bins.append({"low": lo, "high": hi, "count": float(count), "confidence": avg_conf, "accuracy": avg_acc})
    return float(ece), bins


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 strictly on validation logits by minimizing NLL."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=int)

    def objective(log_temp: float) -> float:
        temp = float(np.exp(log_temp))
        return compute_nll(logits / temp, labels, from_logits=True)

    res = minimize_scalar(objective, bounds=(np.log(0.1), np.log(10.0)), method="bounded")
    return float(np.exp(res.x))


def evaluate_calibration(
    logits: np.ndarray,
    y_true: np.ndarray,
    temperature: float,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compare uncalibrated (T=1) vs temperature-scaled probabilities."""
    probs_before = softmax(logits, axis=1)
    probs_after = softmax(logits / max(temperature, 1e-6), axis=1)
    ece_before, bins_before = compute_ece(probs_before, y_true, n_bins=n_bins)
    ece_after, bins_after = compute_ece(probs_after, y_true, n_bins=n_bins)
    return {
        "temperature": float(temperature),
        "before": {
            "ece": ece_before,
            "brier": compute_brier(probs_before, y_true),
            "nll": compute_nll(probs_before, y_true, from_logits=False),
            "bins": bins_before,
        },
        "after": {
            "ece": ece_after,
            "brier": compute_brier(probs_after, y_true),
            "nll": compute_nll(probs_after, y_true, from_logits=False),
            "bins": bins_after,
        },
    }


def plot_reliability_diagram(
    calibration_report: dict[str, Any],
    output_path: Path,
    title_prefix: str = "",
) -> Path:
    """Save side-by-side reliability diagrams before and after temperature scaling."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, stage, label in (
        (axes[0], "before", "Before Temperature Scaling"),
        (axes[1], "after", f"After Temp Scaling (T={calibration_report['temperature']:.2f})"),
    ):
        stats = calibration_report[stage]
        bins = stats["bins"]
        xs = [b["confidence"] for b in bins]
        ys = [b["accuracy"] for b in bins]
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.2, label="Perfect")
        if xs:
            ax.bar(xs, ys, width=0.08, alpha=0.72, edgecolor="black", label="Observed")
        ax.set_title(f"{label}\nECE={stats['ece']:.3f} | Brier={stats['brier']:.3f} | NLL={stats['nll']:.3f}")
        ax.set_xlabel("Confidence")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left")
    axes[0].set_ylabel("Accuracy")
    if title_prefix:
        fig.suptitle(title_prefix, fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path
