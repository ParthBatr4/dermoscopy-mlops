"""PyTorch training and inference engine with class weighting, focal loss, and MC Dropout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax
from torch.utils.data import DataLoader

from dermoscopy.config import AppConfig
from dermoscopy.data.dataset import DermoscopyDataset
from dermoscopy.data.preprocessing import TabularPreprocessor
from dermoscopy.evaluation.metrics import compute_classification_metrics
from dermoscopy.logging_utils import get_logger, seed_everything
from dermoscopy.models.backbones import enable_mc_dropout
from dermoscopy.models.multimodal import build_model

logger = get_logger(__name__)


class FocalLoss(nn.Module):
    """Multiclass focal loss with optional per-class weights."""

    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weight = self.weight if isinstance(self.weight, torch.Tensor) else None
        ce = F.cross_entropy(logits, targets, weight=weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


def build_criterion(
    loss_name: str,
    train_labels: np.ndarray,
    num_classes: int,
    device: torch.device,
    focal_gamma: float = 2.0,
) -> nn.Module:
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float64)
    inv = np.where(counts > 0, counts.sum() / (num_classes * np.maximum(counts, 1.0)), 0.0)
    if inv.sum() > 0:
        inv = inv * (num_classes / inv.sum())
    weights = torch.tensor(inv, dtype=torch.float32, device=device)

    key = loss_name.lower()
    if key == "ce":
        return nn.CrossEntropyLoss()
    if key == "weighted_ce":
        return nn.CrossEntropyLoss(weight=weights)
    if key == "focal":
        return FocalLoss(weight=weights, gamma=focal_gamma)
    raise ValueError(f"Unsupported loss_name='{loss_name}'. Choose ce, weighted_ce, or focal.")


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class FoldTrainResult:
    fold: int
    best_epoch: int
    best_val_balanced_accuracy: float
    val_logits: np.ndarray
    val_probs: np.ndarray
    val_labels: np.ndarray
    val_image_ids: list[str]
    val_groups: list[str]
    checkpoint_path: Path | None
    tabular_preprocessor_dict: dict[str, Any] | None
    model: nn.Module


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, int, str]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    ids_list: list[str] = []
    for imgs, tabs, labels, image_ids in loader:
        imgs = imgs.to(device)
        tabs = tabs.to(device)
        out = model(imgs, tabs)
        logits_list.append(out.detach().cpu().numpy())
        labels_list.append(labels.numpy())
        ids_list.extend(list(image_ids))
    return (
        np.concatenate(logits_list, axis=0),
        np.concatenate(labels_list, axis=0),
        ids_list,
    )


@torch.no_grad()
def predict_mc_dropout(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, int, str]],
    device: torch.device,
    n_passes: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean MC-Dropout probabilities and predictive-entropy uncertainty scores."""
    enable_mc_dropout(model)
    passes: list[np.ndarray] = []
    for _ in range(n_passes):
        logits_chunks: list[np.ndarray] = []
        for imgs, tabs, _labels, _ids in loader:
            imgs = imgs.to(device)
            tabs = tabs.to(device)
            logits_chunks.append(model(imgs, tabs).detach().cpu().numpy())
        passes.append(softmax(np.concatenate(logits_chunks, axis=0), axis=1))
    stacked = np.stack(passes, axis=0)  # (T, N, C)
    mean_probs = stacked.mean(axis=0)
    clipped = np.clip(mean_probs, 1e-12, 1.0)
    entropy = -np.sum(clipped * np.log(clipped), axis=1)
    model.eval()
    return mean_probs, entropy


def train_one_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: AppConfig,
    fold: int = 0,
    seed: int = 42,
    model_name: str | None = None,
    loss_name: str | None = None,
    use_augmentation: bool | None = None,
    use_multimodal: bool | None = None,
    image_size: int | None = None,
    pretrained: bool | None = None,
    epochs: int | None = None,
    checkpoint_path: Path | None = None,
) -> FoldTrainResult:
    """Train one split with preprocessing fitted strictly on train_df only."""
    seed_everything(seed)
    device = get_device()
    classes = list(config.data.classes)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    m_name = model_name or config.training.model_name
    l_name = loss_name or config.training.loss_name
    aug = config.preprocessing.use_augmentation if use_augmentation is None else use_augmentation
    multimodal = config.training.use_multimodal if use_multimodal is None else use_multimodal
    img_size = image_size or config.data.image_size
    is_pretrained = config.training.pretrained if pretrained is None else pretrained
    n_epochs = epochs or config.training.epochs

    # Fit tabular preprocessor STRICTLY on training fold.
    tab_prep: TabularPreprocessor | None = None
    tabular_dim = 1
    if multimodal:
        tab_prep = TabularPreprocessor(
            numeric_cols=list(config.data.tabular_numeric_cols),
            categorical_cols=list(config.data.tabular_categorical_cols),
            forbidden_cols=list(config.data.forbidden_features),
        ).fit(train_df)
        tabular_dim = tab_prep.output_dim

    train_prep_cfg = config.preprocessing.model_copy(update={"use_augmentation": aug})
    eval_prep_cfg = config.preprocessing.model_copy(update={"use_augmentation": False})

    train_ds = DermoscopyDataset(
        train_df,
        classes=classes,
        image_size=img_size,
        preprocessing_cfg=train_prep_cfg,
        tabular_preprocessor=tab_prep,
        is_train=True,
        seed=seed,
        target_col=config.data.target_col,
        image_id_col=config.data.image_id_col,
    )
    val_ds = DermoscopyDataset(
        val_df,
        classes=classes,
        image_size=img_size,
        preprocessing_cfg=eval_prep_cfg,
        tabular_preprocessor=tab_prep,
        is_train=False,
        seed=seed,
        target_col=config.data.target_col,
        image_id_col=config.data.image_id_col,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
    )

    model = build_model(
        model_name=m_name,
        num_classes=len(classes),
        use_multimodal=multimodal,
        tabular_dim=tabular_dim,
        dropout=config.training.dropout,
        pretrained=is_pretrained,
        image_size=img_size,
    ).to(device)

    train_labels = np.array([class_to_idx[str(dx)] for dx in train_df[config.data.target_col]])
    criterion = build_criterion(
        loss_name=l_name,
        train_labels=train_labels,
        num_classes=len(classes),
        device=device,
        focal_gamma=config.training.focal_gamma,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    use_amp = bool(config.training.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_logits = np.zeros((len(val_df), len(classes)), dtype=np.float32)
    best_labels = np.zeros((len(val_df),), dtype=np.int64)
    best_ids: list[str] = []

    for epoch in range(1, n_epochs + 1):
        model.train()
        for imgs, tabs, labels, _ids in train_loader:
            imgs = imgs.to(device)
            tabs = tabs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs, tabs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        val_logits, val_labels, val_ids = predict_loader(model, val_loader, device)
        val_probs = softmax(val_logits, axis=1)
        metrics = compute_classification_metrics(
            val_labels, val_probs, classes, config.data.positive_class
        )
        score = float(metrics["balanced_accuracy"])
        if score >= best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_logits = val_logits
            best_labels = val_labels
            best_ids = val_ids

    if best_state is not None:
        model.load_state_dict(best_state)
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_name": m_name,
                "num_classes": len(classes),
                "classes": classes,
                "use_multimodal": multimodal,
                "tabular_dim": tabular_dim,
                "dropout": config.training.dropout,
                "image_size": img_size,
                "tabular_preprocessor": tab_prep.to_dict() if tab_prep else None,
            },
            checkpoint_path,
        )

    best_probs = softmax(best_logits, axis=1)
    groups = val_df[config.data.group_col].astype(str).tolist()
    return FoldTrainResult(
        fold=fold,
        best_epoch=best_epoch,
        best_val_balanced_accuracy=best_score,
        val_logits=best_logits,
        val_probs=best_probs,
        val_labels=best_labels,
        val_image_ids=best_ids,
        val_groups=groups,
        checkpoint_path=checkpoint_path,
        tabular_preprocessor_dict=tab_prep.to_dict() if tab_prep else None,
        model=model,
    )
