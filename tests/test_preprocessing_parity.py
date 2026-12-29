"""Tests for training-serving preprocessing parity and forbidden-feature guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from pydantic import ValidationError

from dermoscopy.config import DataConfig
from dermoscopy.data.preprocessing import TabularPreprocessor, preprocess_image_np


def test_image_preprocessing_parity_exact() -> None:
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)
    img = Image.fromarray(raw, mode="RGB")

    train_eval = preprocess_image_np(img, image_size=64)
    serving = preprocess_image_np(img, image_size=64)

    assert train_eval.shape == (3, 64, 64)
    assert train_eval.dtype == np.float32
    np.testing.assert_allclose(train_eval, serving, rtol=0.0, atol=0.0)


def test_tabular_preprocessor_parity_and_oov_bucket() -> None:
    train_df = pd.DataFrame(
        {
            "age": [40.0, 60.0, np.nan],
            "sex": ["male", "female", "male"],
            "localization": ["back", "trunk", "face"],
        }
    )
    prep = TabularPreprocessor().fit(train_df)
    batch = prep.transform(
        pd.DataFrame({"age": [np.nan], "sex": ["non_binary_oov"], "localization": ["back"]})
    )[0]
    single = prep.transform_row({"age": None, "sex": "non_binary_oov", "localization": "back"})
    np.testing.assert_allclose(batch, single, rtol=0.0, atol=1e-7)

    # Round-trip serialization parity.
    restored = TabularPreprocessor.from_dict(prep.to_dict())
    single2 = restored.transform_row({"age": None, "sex": "non_binary_oov", "localization": "back"})
    np.testing.assert_allclose(single, single2, rtol=0.0, atol=1e-7)


@pytest.mark.parametrize("bad_col", ["dx_type", "lesion_id", "image_id"])
def test_forbidden_features_blocked_in_config_and_preprocessor(bad_col: str) -> None:
    with pytest.raises(ValidationError):
        DataConfig(tabular_categorical_cols=["sex", bad_col])

    prep = TabularPreprocessor(categorical_cols=["sex", bad_col])
    with pytest.raises(ValueError, match="Forbidden feature"):
        prep.fit(pd.DataFrame({"age": [50], "sex": ["male"], bad_col: ["x"]}))
