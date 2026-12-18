from __future__ import annotations

import random
from collections import defaultdict
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(30),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(0.04, 0.04),
                    scale=(0.8, 1.2),
                    shear=20,
                ),
                transforms.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.25, hue=0.04),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.14), ratio=(0.3, 3.3)),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_imagefolder_loaders(
    data_dir: Path,
    image_size: int,
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader, List[str], datasets.ImageFolder, torch.Tensor]:
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    train_dataset = datasets.ImageFolder(train_dir, transform=build_transforms(image_size, train=True))
    val_dataset = datasets.ImageFolder(val_dir, transform=build_transforms(image_size, train=False))

    class_weights = compute_class_weights(train_dataset)
    sampler = build_weighted_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, train_dataset.classes, train_dataset, class_weights


class PredictImageDataset(Dataset):
    def __init__(self, image_path: Path, image_size: int) -> None:
        self.image_path = image_path
        self.transform = build_transforms(image_size, train=False)

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> torch.Tensor:
        image = Image.open(self.image_path).convert("RGB")
        return self.transform(image)


def load_single_image(image_path: Path, image_size: int) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    transform = build_transforms(image_size, train=False)
    return transform(image)


def load_tta_images(image_path: Path, image_size: int, tta_runs: int) -> torch.Tensor:
    image = Image.open(image_path).convert("RGB")
    base_transform = build_transforms(image_size, train=False)
    tta_transform = build_transforms(image_size, train=True)
    images = [base_transform(image)]
    for _ in range(tta_runs):
        images.append(tta_transform(image))
    return torch.stack(images, dim=0)


def sample_support_examples(
    dataset: datasets.ImageFolder,
    shots_per_class: int = 3,
) -> Dict[int, List[Tuple[Path, int]]]:
    index_by_class: Dict[int, List[Tuple[Path, int]]] = defaultdict(list)
    for path, label in dataset.samples:
        index_by_class[label].append((Path(path), label))

    support: Dict[int, List[Tuple[Path, int]]] = {}
    for label, samples in index_by_class.items():
        k = min(shots_per_class, len(samples))
        support[label] = random.sample(samples, k=k)
    return support


def load_support_images(
    support_set: Dict[int, List[Tuple[Path, int]]],
    image_size: int,
) -> Dict[int, torch.Tensor]:
    transform = build_transforms(image_size, train=False)
    tensors: Dict[int, torch.Tensor] = {}
    for label, samples in support_set.items():
        images = []
        for path, _ in samples:
            image = Image.open(path).convert("RGB")
            images.append(transform(image))
        tensors[label] = torch.stack(images, dim=0)
    return tensors


def compute_class_weights(dataset: datasets.ImageFolder) -> torch.Tensor:
    class_counts = Counter(dataset.targets)
    counts = np.array([class_counts[index] for index in range(len(dataset.classes))], dtype=np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_weighted_sampler(dataset: datasets.ImageFolder) -> WeightedRandomSampler:
    class_counts = Counter(dataset.targets)
    sample_weights = [1.0 / class_counts[target] for target in dataset.targets]
    sampler_weights = torch.tensor(sample_weights, dtype=torch.float32)
    return WeightedRandomSampler(
        weights=sampler_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
