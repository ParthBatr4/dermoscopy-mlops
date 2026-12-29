"""OOF probability ensemble with paired lesion-grouped bootstrap significance gate."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import balanced_accuracy_score


def evaluate_ensemble_significance(
    y_true: np.ndarray,
    best_probs: np.ndarray,
    candidate_probs: np.ndarray,
    groups: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Keep 50/50 ensemble ONLY if bootstrap 95% CI of Δ(balanced accuracy) excludes <= 0."""
    ens_probs = 0.5 * (best_probs + candidate_probs)
    best_ba = float(balanced_accuracy_score(y_true, best_probs.argmax(axis=1)))
    cand_ba = float(balanced_accuracy_score(y_true, candidate_probs.argmax(axis=1)))
    ens_ba = float(balanced_accuracy_score(y_true, ens_probs.argmax(axis=1)))
    delta = ens_ba - best_ba

    rng = np.random.default_rng(seed)
    groups_arr = np.asarray(groups).astype(str)
    unique_groups = np.unique(groups_arr)
    g2i = {g: np.flatnonzero(groups_arr == g) for g in unique_groups}
    deltas: list[float] = []
    for _ in range(n_bootstrap):
        chosen = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        idx = np.concatenate([g2i[g] for g in chosen])
        b = float(balanced_accuracy_score(y_true[idx], best_probs[idx].argmax(axis=1)))
        e = float(balanced_accuracy_score(y_true[idx], ens_probs[idx].argmax(axis=1)))
        deltas.append(e - b)

    ci_low = float(np.percentile(deltas, 2.5))
    ci_high = float(np.percentile(deltas, 97.5))
    keep = bool(ci_low > 0.0)
    return {
        "best_single_balanced_accuracy": best_ba,
        "runner_up_balanced_accuracy": cand_ba,
        "ensemble_balanced_accuracy": ens_ba,
        "delta_balanced_accuracy": delta,
        "delta_ci_95_low": ci_low,
        "delta_ci_95_high": ci_high,
        "keep_ensemble": keep,
        "decision_reason": (
            "Ensemble gain exceeds statistical noise (95% CI lower bound > 0)."
            if keep
            else "Ensemble rejected: gain does not exceed statistical noise (95% CI overlaps <= 0)."
        ),
    }
