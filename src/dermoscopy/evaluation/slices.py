"""Slice analysis across sex, age band, body site, and dx_type with sample sizes.

Skin-tone fairness claims are explicitly excluded because reliable Fitzpatrick/skin-tone
annotations are absent from HAM10000 and the synthetic benchmark.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from dermoscopy.evaluation.metrics import compute_classification_metrics


def _age_band(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return pd.cut(
        numeric,
        bins=[-1, 30, 50, 70, 120],
        labels=["<=30", "31-50", "51-70", ">70"],
    ).astype(str).replace("nan", "missing")


def compute_slice_analysis(
    df: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    positive_class: str = "mel",
    min_slice_size: int = 5,
) -> dict[str, Any]:
    """Compute subgroup metrics with explicit sample sizes across clinical metadata slices."""
    work = df.reset_index(drop=True).copy()
    work["_age_band"] = _age_band(work["age"]) if "age" in work.columns else "missing"

    slice_cols = {
        "sex": "sex",
        "age_band": "_age_band",
        "localization": "localization",
        "dx_type": "dx_type",
    }
    output: dict[str, Any] = {
        "skin_tone_fairness_claim": "NOT_MADE",
        "skin_tone_note": "No reliable skin-tone labels available; fairness claims are explicitly omitted.",
        "slices": {},
    }

    for slice_name, col in slice_cols.items():
        if col not in work.columns:
            output["slices"][slice_name] = {}
            continue
        groups: dict[str, Any] = {}
        values = work[col].fillna("missing").astype(str)
        for val in sorted(values.unique()):
            mask = (values == val).to_numpy()
            n_val = int(mask.sum())
            entry: dict[str, Any] = {"n_samples": n_val}
            if n_val >= min_slice_size:
                m = compute_classification_metrics(
                    y_true[mask], probs[mask], classes, positive_class
                )
                entry.update(
                    {
                        "balanced_accuracy": m["balanced_accuracy"],
                        "macro_f1": m["macro_f1"],
                        "melanoma_sensitivity": m["melanoma_sensitivity"],
                        "melanoma_specificity": m["melanoma_specificity"],
                    }
                )
            else:
                entry["note"] = f"Sample size < {min_slice_size}; metrics omitted as unstable."
            groups[val] = entry
        output["slices"][slice_name] = groups
    return output
