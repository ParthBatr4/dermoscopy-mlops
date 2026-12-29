"""Multimodal late-fusion model: image embedding + metadata (age, sex, localization)."""

from __future__ import annotations

import torch
import torch.nn as nn

from dermoscopy.models.backbones import build_backbone


class MultimodalLateFusion(nn.Module):
    """Fuse image backbone embedding with a small MLP over leak-free clinical metadata."""

    def __init__(
        self,
        model_name: str,
        tabular_dim: int,
        num_classes: int,
        dropout: float = 0.2,
        pretrained: bool = False,
        image_size: int = 128,
        tabular_hidden_dim: int = 32,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.tabular_dim = tabular_dim
        self.num_classes = num_classes
        self.backbone, self.image_feature_dim, self._gradcam_layer = build_backbone(
            model_name=model_name,
            pretrained=pretrained,
            image_size=image_size,
        )
        self.tabular_mlp = nn.Sequential(
            nn.Linear(tabular_dim, tabular_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(tabular_hidden_dim, tabular_hidden_dim),
            nn.ReLU(inplace=True),
        )
        fused_dim = self.image_feature_dim + tabular_hidden_dim
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fused_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, tabular: torch.Tensor | None = None) -> torch.Tensor:
        img_emb = self.backbone(x)
        if tabular is None:
            tabular = torch.zeros(
                (x.shape[0], self.tabular_dim), dtype=img_emb.dtype, device=img_emb.device
            )
        tab_emb = self.tabular_mlp(tabular)
        fused = torch.cat([img_emb, tab_emb], dim=1)
        return self.head(fused)

    @property
    def gradcam_target_layer(self) -> nn.Module | None:
        return self._gradcam_layer


def build_model(
    model_name: str,
    num_classes: int,
    use_multimodal: bool = False,
    tabular_dim: int = 1,
    dropout: float = 0.2,
    pretrained: bool = False,
    image_size: int = 128,
) -> nn.Module:
    """Factory creating either image-only or multimodal late-fusion classifier."""
    from dermoscopy.models.backbones import VisionClassifier

    if use_multimodal:
        return MultimodalLateFusion(
            model_name=model_name,
            tabular_dim=tabular_dim,
            num_classes=num_classes,
            dropout=dropout,
            pretrained=pretrained,
            image_size=image_size,
        )
    return VisionClassifier(
        model_name=model_name,
        num_classes=num_classes,
        dropout=dropout,
        pretrained=pretrained,
        image_size=image_size,
    )
