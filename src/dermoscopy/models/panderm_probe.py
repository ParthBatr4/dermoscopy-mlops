"""PanDerm base frozen-feature linear probe wrapper with license & overlap audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from dermoscopy.constants import PANDERM_METADATA
from dermoscopy.logging_utils import get_logger

logger = get_logger(__name__)


def check_panderm_readiness(weights_path: str | None) -> dict[str, Any]:
    """Audit local PanDerm checkpoint availability, license, and test-overlap caveats."""
    path_obj = Path(weights_path) if weights_path else None
    available = bool(path_obj is not None and path_obj.exists())
    return {
        **PANDERM_METADATA,
        "weights_path": str(path_obj) if path_obj else None,
        "weights_available": available,
        "status": "READY" if available else "SKIPPED_WEIGHTS_NOT_PROVIDED",
        "action_required": (
            None
            if available
            else (
                "PanDerm weights are gated and licensed CC-BY-NC (non-commercial research). "
                "Register at https://huggingface.co / https://github.com/SiyuanYan1/PanDerm, "
                "download the base checkpoint locally, and set panderm.weights_path in YAML."
            )
        ),
    }


def fit_frozen_linear_probe(
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    val_embeddings: np.ndarray,
    seed: int = 42,
    c_value: float = 1.0,
) -> tuple[np.ndarray, LogisticRegression, StandardScaler]:
    """Fit StandardScaler + class-balanced LogisticRegression strictly on train fold embeddings."""
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(train_embeddings)
    x_va = scaler.transform(val_embeddings)
    clf = LogisticRegression(
        C=c_value,
        max_iter=1000,
        class_weight="balanced",
        random_state=seed,
    )
    clf.fit(x_tr, train_labels)
    probs = clf.predict_proba(x_va)
    return probs, clf, scaler
