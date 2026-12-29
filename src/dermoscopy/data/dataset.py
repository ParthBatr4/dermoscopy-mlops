"""PyTorch Dataset wrapper using the shared preprocessing module."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from dermoscopy.config import PreprocessingConfig
from dermoscopy.data.preprocessing import (
    TabularPreprocessor,
    augment_image_pil,
    preprocess_image_np,
)


class DermoscopyDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int, str]]):
    """Dataset returning ``(image_tensor, tabular_tensor, label_idx, image_id)``."""

    def __init__(
        self,
        df: pd.DataFrame,
        classes: list[str],
        image_size: int,
        preprocessing_cfg: PreprocessingConfig,
        tabular_preprocessor: TabularPreprocessor | None = None,
        is_train: bool = False,
        seed: int = 42,
        target_col: str = "dx",
        image_id_col: str = "image_id",
    ) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.image_size = image_size
        self.preprocessing_cfg = preprocessing_cfg
        self.tabular_preprocessor = tabular_preprocessor
        self.is_train = is_train
        self.target_col = target_col
        self.image_id_col = image_id_col
        self.rng = np.random.default_rng(seed)
        if self.tabular_preprocessor is not None and self.tabular_preprocessor.is_fitted:
            self.tabular_matrix = self.tabular_preprocessor.transform(self.df)
        else:
            self.tabular_matrix = np.zeros((len(self.df), 1), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, str]:
        row: Any = self.df.iloc[idx]
        img_path = Path(str(row["image_path"]))
        with Image.open(img_path) as raw_img:
            img = raw_img.convert("RGB")
            if self.is_train and self.preprocessing_cfg.use_augmentation:
                img = augment_image_pil(
                    img,
                    rng=self.rng,
                    horizontal_flip=self.preprocessing_cfg.horizontal_flip,
                    vertical_flip=self.preprocessing_cfg.vertical_flip,
                    rotation_degrees=self.preprocessing_cfg.rotation_degrees,
                    color_jitter=self.preprocessing_cfg.color_jitter,
                )
            arr = preprocess_image_np(
                img,
                image_size=self.image_size,
                mean=self.preprocessing_cfg.mean,
                std=self.preprocessing_cfg.std,
            )
        label = self.class_to_idx[str(row[self.target_col])]
        tab = self.tabular_matrix[idx]
        return (
            torch.from_numpy(arr),
            torch.from_numpy(tab.copy()),
            int(label),
            str(row[self.image_id_col]),
        )
