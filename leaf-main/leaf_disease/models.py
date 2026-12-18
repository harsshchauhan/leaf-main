from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


class CNNEncoder(nn.Module):
    def __init__(self, embedding_dim: int = 128, backbone: str = "efficientnet_b0", use_pretrained: bool = True) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.embedding_dim = embedding_dim

        if backbone == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if use_pretrained else None
            try:
                backbone_model = models.resnet50(weights=weights)
            except Exception:
                backbone_model = models.resnet50(weights=None)
            feature_dim = backbone_model.fc.in_features
            self.features = nn.Sequential(*list(backbone_model.children())[:-1])
        elif backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if use_pretrained else None
            try:
                backbone_model = models.efficientnet_b0(weights=weights)
            except Exception:
                backbone_model = models.efficientnet_b0(weights=None)
            feature_dim = backbone_model.classifier[1].in_features
            self.features = backbone_model.features
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
        else:
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.projection = nn.Linear(256, embedding_dim)
            self.pool = None

        if backbone in {"resnet50", "efficientnet_b0"}:
            self.projection = nn.Sequential(
                nn.Flatten(),
                nn.BatchNorm1d(feature_dim),
                nn.Dropout(p=0.35),
                nn.Linear(feature_dim, 256),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(256),
                nn.Dropout(p=0.35),
                nn.Linear(256, embedding_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.2),
            )

            for parameter in self.features.parameters():
                parameter.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        if self.backbone_name == "efficientnet_b0":
            x = self.pool(x)
        if self.backbone_name not in {"resnet50", "efficientnet_b0"}:
            x = torch.flatten(x, start_dim=1)
        x = self.projection(x)
        return x

    def unfreeze_top_layers(self) -> None:
        if self.backbone_name == "resnet50":
            for parameter in list(self.features[-1].parameters()):
                parameter.requires_grad = True
        elif self.backbone_name == "efficientnet_b0":
            for block in list(self.features.children())[-2:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True

    def get_gradcam_layer(self) -> nn.Module | None:
        if self.backbone_name == "resnet50":
            return self.features[7][-1].conv3
        if self.backbone_name == "efficientnet_b0":
            return self.features[-1][0]
        return self.features[-3]


class LeafDiseaseNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        embedding_dim: int = 128,
        backbone: str = "efficientnet_b0",
        use_pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = CNNEncoder(
            embedding_dim=embedding_dim,
            backbone=backbone,
            use_pretrained=use_pretrained,
        )
        if backbone in {"resnet50", "efficientnet_b0"}:
            self.classifier = nn.Sequential(
                nn.Linear(embedding_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.5),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.3),
                nn.Linear(128, num_classes),
            )
        else:
            self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.encoder(x)
        logits = self.classifier(embeddings)
        return logits, embeddings


class PrototypeFewShot(nn.Module):
    def __init__(self, encoder: CNNEncoder) -> None:
        super().__init__()
        self.encoder = encoder

    @torch.no_grad()
    def build_prototypes(self, support_tensors: Dict[int, torch.Tensor], device: torch.device) -> Dict[int, torch.Tensor]:
        prototypes: Dict[int, torch.Tensor] = {}
        self.encoder.eval()
        for label, batch in support_tensors.items():
            embeddings = self.encoder(batch.to(device))
            prototypes[label] = embeddings.mean(dim=0)
        return prototypes

    @torch.no_grad()
    def predict(self, query: torch.Tensor, prototypes: Dict[int, torch.Tensor], device: torch.device) -> Dict[int, float]:
        self.encoder.eval()
        embedding = self.encoder(query.to(device)).squeeze(0)
        distances = {}
        for label, proto in prototypes.items():
            distances[label] = torch.norm(embedding - proto, p=2).item()

        neg_dist = torch.tensor([-dist for dist in distances.values()], device=device)
        probs = F.softmax(neg_dist, dim=0).tolist()
        return {label: prob for label, prob in zip(distances.keys(), probs)}
