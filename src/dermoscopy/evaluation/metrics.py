
"""Classification metrics and lesion-grouped bootstrap 95% confidence intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    positive_class: str = "mel",
) -> dict[str, Any]:
    """Compute core multiclass + melanoma-binary metrics from saved probabilities."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    y_pred = probs.argmax(axis=1)
    n_classes = len(classes)

    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    present_classes = np.unique(y_true)
    if len(present_classes) >= 2:
        try:
            macro_auroc = float(
                roc_auc_score(
                    y_true,
                    probs,
                    multi_class="ovr",
                    average="macro",
                    labels=list(range(n_classes)),
                )
            )
        except ValueError:
            # Fallback when a class has zero positives in a small subset/bootstrap draw.
            aucs: list[float] = []
            for c_idx in present_classes:
                binary_y = (y_true == c_idx).astype(int)
                if 0 < binary_y.sum() < len(binary_y):
                    aucs.append(float(roc_auc_score(binary_y, probs[:, c_idx])))
            macro_auroc = float(np.mean(aucs)) if aucs else float("nan")
    else:
        macro_auroc = float("nan")

    precision, recall, f1_per, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(n_classes)),
        average=None,
        zero_division=0,
    )

    per_class = {
        cls_name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1_per[i]),
            "support": int(support[i]),
        }
        for i, cls_name in enumerate(classes)
    }

    pos_idx = classes.index(positive_class)
    y_pos_true = (y_true == pos_idx).astype(int)
    y_pos_pred = (y_pred == pos_idx).astype(int)

    tp = int(((y_pos_true == 1) & (y_pos_pred == 1)).sum())
    fn = int(((y_pos_true == 1) & (y_pos_pred == 0)).sum())
    tn = int(((y_pos_true == 0) & (y_pos_pred == 0)).sum())
    fp = int(((y_pos_true == 0) & (y_pos_pred == 1)).sum())

    mel_sens = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    mel_spec = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist()

    return {
        "n_samples": int(len(y_true)),
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "macro_auroc": macro_auroc,
        "melanoma_sensitivity": mel_sens,
        "melanoma_specificity": mel_spec,
        "per_class": per_class,
        "confusion_matrix": cm,
        "classes": list(classes),
        "positive_class": positive_class,
    }


def grouped_bootstrap_cis(
    y_true: np.ndarray,
    probs: np.ndarray,
    groups: np.ndarray | None,
    classes: list[str],
    positive_class: str = "mel",
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute 95% bootstrap CIs resampling whole lesions when group IDs exist."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    rng = np.random.default_rng(seed)

    if groups is not None and len(groups) == len(y_true):
        groups_arr = np.asarray(groups).astype(str)
        unique_groups = np.unique(groups_arr)
        group_to_indices = {g: np.flatnonzero(groups_arr == g) for g in unique_groups}
        grouped = True
    else:
        unique_groups = np.array([])
        group_to_indices = {}
        grouped = False

    tracked_keys = (
        "balanced_accuracy",
        "macro_f1",
        "macro_auroc",
        "melanoma_sensitivity",
        "melanoma_specificity",
    )

    samples: dict[str, list[float]] = {k: [] for k in tracked_keys}

    for _ in range(n_bootstrap):
        if grouped:
            chosen = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            idx = np.concatenate([group_to_indices[g] for g in chosen])
        else:
            idx = rng.integers(0, len(y_true), size=len(y_true))

        m = compute_classification_metrics(
            y_true[idx],
            probs[idx],
            classes,
            positive_class,
        )

        for k in tracked_keys:
            val = float(m[k])
            if not np.isnan(val):
                samples[k].append(val)

    point = compute_classification_metrics(
        y_true,
        probs,
        classes,
        positive_class,
    )

    cis: dict[str, dict[str, float]] = {}

    for k in tracked_keys:
        vals = np.asarray(samples[k], dtype=float)

        if len(vals) == 0:
            cis[k] = {
                "point": float(point[k]),
                "ci_low": float("nan"),
                "ci_high": float("nan"),
            }
        else:
            cis[k] = {
                "point": float(point[k]),
                "ci_low": float(np.percentile(vals, 2.5)),
                "ci_high": float(np.percentile(vals, 97.5)),
            }

    return cis
