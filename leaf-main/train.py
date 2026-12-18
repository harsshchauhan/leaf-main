from __future__ import annotations

import argparse
from pathlib import Path

from utils import (
    build_transfer_model,
    compile_model,
    create_data_generators,
    evaluate_model,
    get_callbacks,
    merge_histories,
    plot_training_history,
    save_json,
    seed_everything,
    unfreeze_last_layers,
)


def train_pipeline(
    data_dir: Path,
    output_dir: Path,
    backbone: str,
    image_size: int,
    batch_size: int,
    head_epochs: int,
    finetune_epochs: int,
    learning_rate: float,
    finetune_learning_rate: float,
    label_smoothing: float,
    unfreeze_layers: int,
) -> None:
    seed_everything(42)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build augmented directory loaders and compute class weights from the observed class distribution.
    print("Preparing generators with augmentation and normalization...")
    train_generator, validation_generator, class_names, class_weights = create_data_generators(
        data_dir=data_dir,
        image_size=(image_size, image_size),
        batch_size=batch_size,
    )
    save_json(output_dir / "class_labels.json", class_names)
    save_json(output_dir / "class_weights.json", class_weights)

    print(f"Building transfer model with backbone={backbone} ...")
    model, base_model = build_transfer_model(
        num_classes=train_generator.num_classes,
        image_size=(image_size, image_size),
        backbone=backbone,
    )
    compile_model(model, learning_rate=learning_rate, label_smoothing=label_smoothing)

    callbacks = get_callbacks(output_dir)
    # Stage 1 learns a strong task-specific head while the pretrained visual backbone stays frozen.
    print("Stage 1/2: training custom classification head...")
    head_history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=head_epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # Stage 2 unfreezes the deepest backbone layers to improve fine-grained disease separation.
    print(f"Stage 2/2: fine-tuning last {unfreeze_layers} backbone layers...")
    unfreeze_last_layers(base_model, num_layers=unfreeze_layers)
    compile_model(model, learning_rate=finetune_learning_rate, label_smoothing=label_smoothing)
    finetune_history = model.fit(
        train_generator,
        validation_data=validation_generator,
        epochs=head_epochs + finetune_epochs,
        initial_epoch=len(head_history.history.get("loss", [])),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    final_model_path = output_dir / "leaf_disease_model.h5"
    model.save(final_model_path)
    print(f"Saved final model to {final_model_path}")

    merged_history = merge_histories(head_history, finetune_history)
    plot_training_history(merged_history, output_dir)
    evaluation = evaluate_model(model, validation_generator, class_names, output_dir)
    save_json(
        output_dir / "training_summary.json",
        {
            "backbone": backbone,
            "image_size": image_size,
            "batch_size": batch_size,
            "head_epochs": head_epochs,
            "finetune_epochs": finetune_epochs,
            "learning_rate": learning_rate,
            "finetune_learning_rate": finetune_learning_rate,
            "label_smoothing": label_smoothing,
            "unfreeze_layers": unfreeze_layers,
            "final_val_accuracy": merged_history.get("val_accuracy", [None])[-1],
            "final_val_loss": merged_history.get("val_loss", [None])[-1],
            "class_wise_accuracy": {
                class_names[index]: round(score, 4)
                for index, score in enumerate(evaluation["class_wise_accuracy"])
            },
        },
    )

    print("Training complete.")
    print(f"Best model checkpoint: {output_dir / 'best_leaf_model.h5'}")
    print(f"Confusion matrix: {output_dir / 'confusion_matrix.png'}")
    print(f"Training curves: {output_dir / 'training_curves.png'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a high-performance TensorFlow leaf disease detector.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset root containing train/ and val/ or validation/")
    parser.add_argument("--output-dir", type=Path, default=Path("tf_artifacts"), help="Directory to save model and reports")
    parser.add_argument("--backbone", type=str, default="efficientnetb0", choices=["efficientnetb0", "resnet50"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-epochs", type=int, default=20)
    parser.add_argument("--finetune-epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--finetune-learning-rate", type=float, default=1e-5)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--unfreeze-layers", type=int, default=25)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    train_pipeline(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        backbone=args.backbone,
        image_size=args.image_size,
        batch_size=args.batch_size,
        head_epochs=args.head_epochs,
        finetune_epochs=args.finetune_epochs,
        learning_rate=args.learning_rate,
        finetune_learning_rate=args.finetune_learning_rate,
        label_smoothing=args.label_smoothing,
        unfreeze_layers=args.unfreeze_layers,
    )
