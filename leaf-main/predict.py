from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from utils import (
    decode_prediction,
    format_top_predictions,
    generate_gradcam,
    load_class_names,
    load_trained_model,
    predict_with_tta,
    preprocess_image,
)


def predict_leaf_disease(
    image_path: Path,
    model_path: Path,
    class_labels_path: Path,
    tta_runs: int = 5,
    confidence_threshold: float = 0.70,
    gradcam_output: Path | None = None,
) -> Dict[str, Any]:
    model = load_trained_model(model_path)
    class_names = load_class_names(class_labels_path)
    image_batch, image_array = preprocess_image(image_path)

    # Test-time augmentation averages multiple augmented views instead of trusting a single forward pass.
    probabilities = predict_with_tta(model, image_batch, tta_runs=tta_runs)
    top_predictions = format_top_predictions(probabilities, class_names, top_k=3)
    predicted_label, confidence = top_predictions[0]
    plant_name, disease_name = decode_prediction(predicted_label)
    warning = "Model uncertain - try better image" if confidence < confidence_threshold else None

    gradcam_path = None
    if gradcam_output is not None:
        gradcam_path = generate_gradcam(
            model=model,
            image_array=image_array,
            output_path=gradcam_output,
            class_index=max(class_names, key=lambda idx: probabilities[idx]),
        )

    return {
        "predicted_label": predicted_label,
        "plant_name": plant_name,
        "disease_name": disease_name,
        "confidence": round(float(confidence), 4),
        "top_predictions": [
            {"label": label, "confidence": round(float(score), 4)}
            for label, score in top_predictions
        ],
        "low_confidence_message": warning,
        "gradcam_path": gradcam_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run TensorFlow leaf disease inference with TTA and Grad-CAM.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, default=Path("tf_artifacts/leaf_disease_model.h5"))
    parser.add_argument("--class-labels", type=Path, default=Path("tf_artifacts/class_labels.json"))
    parser.add_argument("--tta-runs", type=int, default=5)
    parser.add_argument("--confidence-threshold", type=float, default=0.70)
    parser.add_argument("--gradcam-output", type=Path, default=Path("tf_artifacts/gradcam/latest_gradcam.png"))
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    result = predict_leaf_disease(
        image_path=args.image,
        model_path=args.model_path,
        class_labels_path=args.class_labels,
        tta_runs=args.tta_runs,
        confidence_threshold=args.confidence_threshold,
        gradcam_output=args.gradcam_output,
    )
    print(json.dumps(result, indent=2))
