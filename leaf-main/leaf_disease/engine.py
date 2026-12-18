from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from leaf_disease.config import (
    CLASS_NAMES_NAME,
    CNN_MODEL_NAME,
    MODEL_META_NAME,
    PROTOTYPES_NAME,
    TrainConfig,
)
from leaf_disease.data import (
    build_imagefolder_loaders,
    load_single_image,
    load_support_images,
    load_tta_images,
    sample_support_examples,
)
from leaf_disease.gradcam import generate_gradcam_overlay
from leaf_disease.models import LeafDiseaseNet, PrototypeFewShot
from leaf_disease.recommendations import get_recommendations, prettify_class_name, split_class_name
from utils import seed_everything


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(path: Path, payload: Dict[str, object] | List[str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_training_artifacts(
    artifacts_dir: Path,
    class_names: List[str],
    prototypes: Dict[int, torch.Tensor],
    config: TrainConfig,
    best_val_acc: float,
    temperature: float,
) -> None:
    save_json(artifacts_dir / CLASS_NAMES_NAME, class_names)
    save_json(
        artifacts_dir / MODEL_META_NAME,
        {
            "image_size": config.image_size,
            "embedding_dim": config.embedding_dim,
            "num_classes": len(class_names),
            "shots_per_class": 3,
            "best_val_acc": round(best_val_acc, 4),
            "backbone": config.backbone,
            "temperature": round(float(temperature), 4),
            "tta_runs": config.tta_runs,
        },
    )
    torch.save({str(label): tensor.cpu() for label, tensor in prototypes.items()}, artifacts_dir / PROTOTYPES_NAME)


@torch.no_grad()
def evaluate_model(
    model: LeafDiseaseNet,
    data_loader,
    device: torch.device,
    criterion: nn.Module,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)
        logits, _ = model(images)
        loss = criterion(logits, labels)
        total_loss += loss.item() * images.size(0)
        predictions = logits.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return average_loss, accuracy


@torch.no_grad()
def collect_logits_and_labels(
    model: LeafDiseaseNet,
    data_loader,
    device: torch.device,
) -> Tuple[Tensor, Tensor]:
    model.eval()
    logits_batches: List[Tensor] = []
    label_batches: List[Tensor] = []
    for images, labels in data_loader:
        logits, _ = model(images.to(device))
        logits_batches.append(logits.detach())
        label_batches.append(labels.to(device))
    return torch.cat(logits_batches, dim=0), torch.cat(label_batches, dim=0)


def tune_temperature(
    model: LeafDiseaseNet,
    val_loader,
    device: torch.device,
    initial_temperature: float,
) -> float:
    logits, labels = collect_logits_and_labels(model, val_loader, device)
    temperature = nn.Parameter(torch.ones(1, device=device) * initial_temperature)
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / temperature.clamp(min=0.5, max=5.0), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(temperature.detach().clamp(min=0.5, max=5.0).item())


def train_model(config: TrainConfig) -> None:
    from tqdm import tqdm

    seed_everything(42)
    device = get_device()
    config.artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, class_names, train_dataset, class_weights = build_imagefolder_loaders(
        data_dir=config.data_dir,
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )

    model = LeafDiseaseNet(
        num_classes=len(class_names),
        embedding_dim=config.embedding_dim,
        backbone=config.backbone,
        use_pretrained=config.use_pretrained,
    ).to(device)
    model.encoder.unfreeze_top_layers()

    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=config.label_smoothing,
    )

    best_val_acc = 0.0
    best_val_loss = float("inf")
    patience = 0
    early_stop_patience = 7

    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.epochs} - train"):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits, _ = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            predictions = logits.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = evaluate_model(model, val_loader, device, criterion)
        scheduler.step(val_loss)

        print(
            f"epoch={epoch + 1} "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f} "
            f"lr={optimizer.param_groups[0]['lr']:.6f}"
        )

        improved = val_loss < best_val_loss or val_acc > best_val_acc
        if improved:
            best_val_loss = min(best_val_loss, val_loss)
            best_val_acc = max(best_val_acc, val_acc)
            torch.save(model.state_dict(), config.artifacts_dir / CNN_MODEL_NAME)
            patience = 0
        else:
            patience += 1
            if patience >= early_stop_patience:
                print(f"Early stopping triggered at epoch {epoch + 1}.")
                break

    best_model = load_trained_model(
        config.artifacts_dir,
        len(class_names),
        config.embedding_dim,
        device,
        backbone=config.backbone,
    )
    tuned_temperature = tune_temperature(best_model, val_loader, device, config.temperature_init)

    support_set = sample_support_examples(train_dataset, shots_per_class=3)
    support_tensors = load_support_images(support_set, image_size=config.image_size)
    few_shot = PrototypeFewShot(best_model.encoder)
    prototypes = few_shot.build_prototypes(support_tensors, device)
    save_training_artifacts(
        config.artifacts_dir,
        class_names,
        prototypes,
        config,
        best_val_acc,
        tuned_temperature,
    )

    print(
        "Training complete. "
        f"Saved model, metadata, calibrated temperature={tuned_temperature:.3f}, "
        f"and {len(prototypes)} class prototypes to {config.artifacts_dir}."
    )


def load_trained_model(
    artifacts_dir: Path,
    num_classes: int,
    embedding_dim: int,
    device: torch.device,
    backbone: str = "custom_cnn",
) -> LeafDiseaseNet:
    model = LeafDiseaseNet(
        num_classes=num_classes,
        embedding_dim=embedding_dim,
        backbone=backbone,
        use_pretrained=False,
    ).to(device)
    state_dict = torch.load(artifacts_dir / CNN_MODEL_NAME, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_artifacts(artifacts_dir: Path, device: torch.device) -> Dict[str, object]:
    class_names: List[str] = load_json(artifacts_dir / CLASS_NAMES_NAME)
    metadata = load_json(artifacts_dir / MODEL_META_NAME)
    prototypes_raw = torch.load(artifacts_dir / PROTOTYPES_NAME, map_location=device)
    prototypes = {int(label): tensor.to(device) for label, tensor in prototypes_raw.items()}
    model = load_trained_model(
        artifacts_dir,
        len(class_names),
        int(metadata["embedding_dim"]),
        device,
        backbone=str(metadata.get("backbone", "custom_cnn")),
    )
    return {
        "class_names": class_names,
        "metadata": metadata,
        "prototypes": prototypes,
        "model": model,
    }


def build_probability_tables(
    model: LeafDiseaseNet,
    query_batch: torch.Tensor,
    prototypes: Dict[int, torch.Tensor],
    temperature: float,
    device: torch.device,
) -> Tuple[Tensor, Tensor]:
    batch = query_batch.to(device)
    logits, _ = model(batch)
    cnn_probs = torch.softmax(logits / max(temperature, 1e-3), dim=1)

    few_shot = PrototypeFewShot(model.encoder)
    proto_probs: List[Tensor] = []
    for index in range(batch.size(0)):
        proto_prediction = few_shot.predict(query=batch[index : index + 1], prototypes=prototypes, device=device)
        proto_probs.append(
            torch.tensor(
                [proto_prediction.get(class_index, 0.0) for class_index in range(cnn_probs.size(1))],
                dtype=torch.float32,
                device=device,
            )
        )

    prototype_probs = torch.stack(proto_probs, dim=0)
    return cnn_probs, prototype_probs


@torch.no_grad()
def predict_tensor(
    query: torch.Tensor,
    artifacts_dir: Path,
    image_size: Optional[int] = None,
    embedding_dim: Optional[int] = None,
    save_gradcam: bool = False,
) -> Dict[str, object]:
    device = get_device()
    artifacts = load_artifacts(artifacts_dir, device)
    class_names: List[str] = artifacts["class_names"]  # type: ignore[assignment]
    metadata: Dict[str, object] = artifacts["metadata"]  # type: ignore[assignment]
    model: LeafDiseaseNet = artifacts["model"]  # type: ignore[assignment]
    prototypes: Dict[int, torch.Tensor] = artifacts["prototypes"]  # type: ignore[assignment]

    final_image_size = int(image_size or metadata["image_size"])
    final_embedding_dim = int(embedding_dim or metadata["embedding_dim"])
    if hasattr(model.classifier, "in_features") and model.classifier.in_features != final_embedding_dim:
        raise ValueError("Model embedding dimension does not match metadata.")

    query_batch = query.unsqueeze(0) if query.dim() == 3 else query
    temperature = float(metadata.get("temperature", 1.0))

    cnn_probs, prototype_probs = build_probability_tables(
        model=model,
        query_batch=query_batch,
        prototypes=prototypes,
        temperature=temperature,
        device=device,
    )

    original_probs = cnn_probs[0]
    augmented_probs = cnn_probs.mean(dim=0)
    flipped_probs = cnn_probs[1:].mean(dim=0) if cnn_probs.size(0) > 1 else original_probs
    ensemble_probs = torch.stack([original_probs, augmented_probs, flipped_probs], dim=0).mean(dim=0)
    prototype_mean = prototype_probs.mean(dim=0)
    blended = 0.75 * ensemble_probs + 0.25 * prototype_mean
    blended = blended / blended.sum()

    blended_scores = [(class_name, blended[class_idx].item()) for class_idx, class_name in enumerate(class_names)]
    blended_scores.sort(key=lambda item: item[1], reverse=True)

    raw_scores = [(class_name, ensemble_probs[class_idx].item()) for class_idx, class_name in enumerate(class_names)]
    raw_scores.sort(key=lambda item: item[1], reverse=True)
    print("Raw calibrated softmax top-3:", [(name, round(score, 4)) for name, score in raw_scores[:3]])

    predicted_class, confidence = blended_scores[0]
    predicted_index = class_names.index(predicted_class)
    recommendations = get_recommendations(predicted_class)
    plant_name, disease_name = split_class_name(predicted_class)
    low_confidence_message = "Model uncertain - try better image" if confidence < 0.70 else None

    gradcam_path = None
    if save_gradcam:
        gradcam_dir = artifacts_dir / "gradcam"
        gradcam_dir.mkdir(parents=True, exist_ok=True)
        gradcam_output = gradcam_dir / "latest_gradcam.png"
        generated = generate_gradcam_overlay(
            model=model,
            input_tensor=query_batch[:1].to(device),
            output_path=gradcam_output,
            class_index=predicted_index,
        )
        gradcam_path = str(generated) if generated is not None else None

    return {
        "predicted_class": predicted_class,
        "predicted_label": prettify_class_name(predicted_class),
        "plant_name": plant_name,
        "disease_name": disease_name,
        "confidence": round(confidence, 4),
        "top_predictions": [(name, round(score, 4)) for name, score in blended_scores[:3]],
        "top_predictions_pretty": [(prettify_class_name(name), round(score, 4)) for name, score in blended_scores[:3]],
        "raw_softmax_top3": [(prettify_class_name(name), round(score, 4)) for name, score in raw_scores[:3]],
        "recommendations": recommendations,
        "low_confidence_message": low_confidence_message,
        "gradcam_path": gradcam_path,
        "metadata": {
            "image_size": final_image_size,
            "embedding_dim": final_embedding_dim,
            "num_classes": len(class_names),
            "temperature": round(temperature, 4),
            "tta_runs": int(metadata.get("tta_runs", max(query_batch.size(0) - 1, 0))),
        },
    }


@torch.no_grad()
def predict_image(
    image_path: Path,
    artifacts_dir: Path,
    image_size: Optional[int] = None,
    embedding_dim: Optional[int] = None,
    save_gradcam: bool = False,
) -> Dict[str, object]:
    metadata = load_json(artifacts_dir / MODEL_META_NAME)
    tta_runs = int(metadata.get("tta_runs", 0))
    if tta_runs > 0:
        query = load_tta_images(image_path, image_size=int(image_size or metadata["image_size"]), tta_runs=tta_runs)
    else:
        query = load_single_image(image_path, image_size=int(image_size or metadata["image_size"])).unsqueeze(0)

    return predict_tensor(
        query=query,
        artifacts_dir=artifacts_dir,
        image_size=image_size,
        embedding_dim=embedding_dim,
        save_gradcam=save_gradcam,
    )


@torch.no_grad()
def predict_uploaded_file(
    file_bytes: bytes,
    artifacts_dir: Path,
    suffix: str = ".jpg",
    save_gradcam: bool = True,
) -> Dict[str, object]:
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        temp_path = Path(tmp_file.name)
        tmp_file.write(file_bytes)
    try:
        return predict_image(
            image_path=temp_path,
            artifacts_dir=artifacts_dir,
            save_gradcam=save_gradcam,
        )
    finally:
        if temp_path.exists():
            temp_path.unlink()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Leaf disease detection and treatment recommendation system")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train the transfer model and prepare few-shot support logic")
    train_parser.add_argument("--data-dir", type=Path, required=True, help="Dataset directory with train/ and val/")
    train_parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--image-size", type=int, default=224)
    train_parser.add_argument("--learning-rate", type=float, default=1e-4)
    train_parser.add_argument("--embedding-dim", type=int, default=128)
    train_parser.add_argument("--num-workers", type=int, default=0)
    train_parser.add_argument("--backbone", type=str, default="efficientnet_b0")
    train_parser.add_argument("--use-pretrained", action="store_true", default=True)
    train_parser.add_argument("--no-pretrained", dest="use_pretrained", action="store_false")
    train_parser.add_argument("--weight-decay", type=float, default=1e-4)
    train_parser.add_argument("--label-smoothing", type=float, default=0.1)
    train_parser.add_argument("--tta-runs", type=int, default=5)
    train_parser.add_argument("--temperature-init", type=float, default=1.0)

    predict_parser = subparsers.add_parser("predict", help="Predict disease and recommend treatment")
    predict_parser.add_argument("--image", type=Path, required=True, help="Path to leaf image")
    predict_parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    predict_parser.add_argument("--image-size", type=int, default=None)
    predict_parser.add_argument("--embedding-dim", type=int, default=None)
    predict_parser.add_argument("--save-gradcam", action="store_true", default=False)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        config = TrainConfig(
            data_dir=args.data_dir,
            image_size=args.image_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            embedding_dim=args.embedding_dim,
            artifacts_dir=args.artifacts_dir,
            num_workers=args.num_workers,
            backbone=args.backbone,
            use_pretrained=args.use_pretrained,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            tta_runs=args.tta_runs,
            temperature_init=args.temperature_init,
        )
        train_model(config)
        return

    if args.command == "predict":
        result = predict_image(
            image_path=args.image,
            artifacts_dir=args.artifacts_dir,
            image_size=args.image_size,
            embedding_dim=args.embedding_dim,
            save_gradcam=args.save_gradcam,
        )
        print(json.dumps(result, indent=2))
