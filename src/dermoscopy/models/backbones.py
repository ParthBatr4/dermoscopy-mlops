"""Image backbones with MC Dropout support and consistent feature-extraction interface."""

from __future__ import annotations

import torch
import torch.nn as nn


class TinyDermCNN(nn.Module):
    """Lightweight deterministic CNN used for fast CI/smoke runs and unit tests."""

    def __init__(self, in_channels: int = 3, feature_dim: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(32, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=False),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.feature_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.features(x)
        return self.pool(fmap).flatten(1)

    @property
    def gradcam_target_layer(self) -> nn.Module:
        return self.features[-1]


class VisionClassifier(nn.Module):
    """Unified image classifier supporting TinyCNN, ResNet18, ConvNeXt-Tiny, and Swin-Tiny."""

    def __init__(
        self,
        model_name: str,
        num_classes: int,
        dropout: float = 0.2,
        pretrained: bool = False,
        image_size: int = 128,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        self.backbone, self.feature_dim, self._gradcam_layer = build_backbone(
            model_name=model_name,
            pretrained=pretrained,
            image_size=image_size,
        )
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feature_dim, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor, tabular: torch.Tensor | None = None) -> torch.Tensor:
        _ = tabular
        feats = self.extract_features(x)
        return self.head(feats)

    @property
    def gradcam_target_layer(self) -> nn.Module | None:
        return self._gradcam_layer


def build_backbone(
    model_name: str,
    pretrained: bool = False,
    image_size: int = 128,
) -> tuple[nn.Module, int, nn.Module | None]:
    """Instantiate a vision backbone returning ``(module, feature_dim, gradcam_layer)``."""
    name = model_name.lower().replace("-", "_")
    if name == "tiny_cnn":
        net = TinyDermCNN()
        return net, net.feature_dim, net.gradcam_target_layer

    if name == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        feat_dim = int(model.fc.in_features)
        model.fc = nn.Identity()
        return model, feat_dim, model.layer4[-1]

    if name == "convnext_tiny":
        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = convnext_tiny(weights=weights)
        feat_dim = int(model.classifier[2].in_features)
        model.classifier = nn.Sequential(model.classifier[0], model.classifier[1])
        return model, feat_dim, model.features[-1]

    if name == "swin_tiny":
        try:
            import timm

            kw: dict[str, object] = {"pretrained": pretrained, "num_classes": 0}
            # Allow smaller image sizes in synthetic dev experiments when using timm.
            if image_size != 224:
                kw["img_size"] = image_size
            model = timm.create_model("swin_tiny_patch4_window7_224", **kw)
            feat_dim = int(model.num_features)
            target_layer = model.layers[-1].blocks[-1].norm1 if hasattr(model, "layers") else None
            return model, feat_dim, target_layer
        except Exception:
            from torchvision.models import Swin_T_Weights, swin_t

            weights = Swin_T_Weights.DEFAULT if pretrained else None
            model = swin_t(weights=weights)
            feat_dim = int(model.head.in_features)
            model.head = nn.Identity()
            return model, feat_dim, model.features[-1]

    raise ValueError(
        f"Unsupported model_name='{model_name}'. "
        "Choose one of: tiny_cnn, resnet18, convnext_tiny, swin_tiny."
    )


def enable_mc_dropout(model: nn.Module) -> None:
    """Keep BatchNorm/LayerNorm in eval mode while enabling Dropout layers for MC Dropout."""
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()
