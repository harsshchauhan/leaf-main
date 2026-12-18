from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

try:
    import torch
except Exception:  # pragma: no cover - torch is optional for the TensorFlow path
    torch = None

try:
    import tensorflow as tf
    from tensorflow.keras import Model, layers
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
except Exception:  # pragma: no cover - TensorFlow may not be installed during syntax-only checks
    tf = None
    Model = Any  # type: ignore[assignment]
    layers = None  # type: ignore[assignment]
    ImageDataGenerator = None  # type: ignore[assignment]


IMAGE_SIZE = (224, 224)
BRIGHTNESS_RANGE = (0.7, 1.3)


def ensure_tensorflow() -> None:
    if tf is None:
        raise ImportError(
            "TensorFlow is not installed. Install it with `pip install tensorflow scikit-learn matplotlib`."
        )


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    if tf is not None:
        tf.random.set_seed(seed)


def save_json(path: Path, payload: Dict[str, Any] | List[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def pretty_prediction_block(result: Dict[str, Any]) -> str:
    top_lines = "\n".join(
        f"- {label}: {float(score) * 100:.2f}%"
        for label, score in result.get("top_predictions_pretty", [])
    )
    low_conf = result.get("low_confidence_message")
    low_conf_line = f"\nWarning: {low_conf}" if low_conf else ""
    return (
        f"Prediction: {result.get('predicted_label')}\n"
        f"Leaf: {result.get('plant_name')}\n"
        f"Disease: {result.get('disease_name')}\n"
        f"Confidence: {float(result.get('confidence', 0.0)) * 100:.2f}%\n"
        f"Top-3:\n{top_lines}{low_conf_line}"
    )


def resolve_split_dirs(data_dir: Path) -> Tuple[Path, Path]:
    train_dir = data_dir / "train"
    for candidate in ("val", "validation"):
        validation_dir = data_dir / candidate
        if train_dir.exists() and validation_dir.exists():
            return train_dir, validation_dir
    raise FileNotFoundError(
        f"Expected dataset structure with train/ and val/ or validation/ inside {data_dir}."
    )


def create_data_generators(
    data_dir: Path,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    batch_size: int = 32,
) -> Tuple[Any, Any, Dict[int, str], Dict[int, float]]:
    ensure_tensorflow()
    train_dir, validation_dir = resolve_split_dirs(data_dir)

    # These augmentation settings intentionally mirror the stronger pipeline requested for robustness.
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=30,
        zoom_range=0.3,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        horizontal_flip=True,
        brightness_range=BRIGHTNESS_RANGE,
        fill_mode="nearest",
    )
    validation_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_datagen.flow_from_directory(
        directory=str(train_dir),
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True,
    )
    validation_generator = validation_datagen.flow_from_directory(
        directory=str(validation_dir),
        target_size=image_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    class_indices = train_generator.class_indices
    class_names = {index: label for label, index in class_indices.items()}
    classes = np.unique(train_generator.classes)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_generator.classes,
    )
    class_weights = {int(class_id): float(weight) for class_id, weight in zip(classes, weights)}
    return train_generator, validation_generator, class_names, class_weights


def build_transfer_model(
    num_classes: int,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    backbone: str = "efficientnetb0",
) -> Tuple[Any, Any]:
    ensure_tensorflow()
    input_shape = (*image_size, 3)
    backbone_key = backbone.lower()

    if backbone_key == "resnet50":
        base_model = tf.keras.applications.ResNet50(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )
    else:
        base_model = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
        )

    base_model.trainable = False
    # The custom classification head adds normalization and regularization on top of ImageNet features.
    inputs = tf.keras.Input(shape=input_shape, name="leaf_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = layers.BatchNormalization(name="head_batch_norm")(x)
    x = layers.Dense(256, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.5, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"leaf_{backbone_key}")
    return model, base_model


def compile_model(model: Any, learning_rate: float, label_smoothing: float = 0.1) -> None:
    ensure_tensorflow()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )


def get_callbacks(output_dir: Path) -> List[Any]:
    ensure_tensorflow()
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_leaf_model.h5"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]


def unfreeze_last_layers(base_model: Any, num_layers: int = 25) -> None:
    base_model.trainable = True
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False
    for layer in base_model.layers[-num_layers:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


def merge_histories(*histories: Any) -> Dict[str, List[float]]:
    merged: Dict[str, List[float]] = {}
    for history in histories:
        if history is None:
            continue
        for key, values in history.history.items():
            merged.setdefault(key, []).extend(values)
    return merged


def plot_training_history(history_data: Dict[str, List[float]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history_data.get("accuracy", []), label="Train Accuracy")
    plt.plot(history_data.get("val_accuracy", []), label="Val Accuracy")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history_data.get("loss", []), label="Train Loss")
    plt.plot(history_data.get("val_loss", []), label="Val Loss")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=200, bbox_inches="tight")
    plt.close()


def evaluate_model(
    model: Any,
    validation_generator: Any,
    class_names: Dict[int, str],
    output_dir: Path,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_generator.reset()
    probabilities = model.predict(validation_generator, verbose=1)
    y_pred = probabilities.argmax(axis=1)
    y_true = validation_generator.classes
    ordered_names = [class_names[index] for index in range(len(class_names))]

    report = classification_report(
        y_true,
        y_pred,
        target_names=ordered_names,
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred)
    class_wise_accuracy = (matrix.diagonal() / np.maximum(matrix.sum(axis=1), 1)).tolist()

    plt.figure(figsize=(14, 12))
    plt.imshow(matrix, interpolation="nearest", cmap="YlGn")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(ordered_names))
    plt.xticks(tick_marks, ordered_names, rotation=90)
    plt.yticks(tick_marks, ordered_names)
    plt.tight_layout()
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.savefig(output_dir / "confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close()

    save_json(output_dir / "classification_report.json", report)
    save_json(
        output_dir / "class_wise_accuracy.json",
        {ordered_names[index]: round(score, 4) for index, score in enumerate(class_wise_accuracy)},
    )
    return {
        "report": report,
        "confusion_matrix": matrix.tolist(),
        "class_wise_accuracy": class_wise_accuracy,
        "y_true": y_true.tolist(),
        "y_pred": y_pred.tolist(),
    }


def load_trained_model(model_path: Path) -> Any:
    ensure_tensorflow()
    return tf.keras.models.load_model(model_path)


def load_class_names(class_names_path: Path) -> Dict[int, str]:
    payload = load_json(class_names_path)
    return {int(key): value for key, value in payload.items()}


def preprocess_image(image_path: Path, image_size: Tuple[int, int] = IMAGE_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    ensure_tensorflow()
    image_bytes = tf.io.read_file(str(image_path))
    image = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32) / 255.0
    array = image.numpy()
    return np.expand_dims(array, axis=0), array


def _tta_augmentor() -> Any:
    ensure_tensorflow()
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(30 / 360.0),
            layers.RandomZoom(0.2),
            layers.RandomTranslation(0.1, 0.1),
            layers.Lambda(lambda x: tf.image.random_brightness(x, max_delta=0.2)),
        ],
        name="tta_augmentor",
    )


def predict_with_tta(
    model: Any,
    image_batch: np.ndarray,
    tta_runs: int = 5,
) -> np.ndarray:
    ensure_tensorflow()
    predictions = [model.predict(image_batch, verbose=0)[0]]
    augmentor = _tta_augmentor()
    tensor_image = tf.convert_to_tensor(image_batch, dtype=tf.float32)
    # Average several augmented views of the same image to reduce single-view prediction variance.
    for _ in range(tta_runs):
        augmented = augmentor(tensor_image, training=True)
        predictions.append(model.predict(augmented.numpy(), verbose=0)[0])
    return np.mean(np.vstack(predictions), axis=0)


def format_top_predictions(probabilities: Iterable[float], class_names: Dict[int, str], top_k: int = 3) -> List[Tuple[str, float]]:
    probs = np.asarray(list(probabilities), dtype=np.float32)
    top_indices = probs.argsort()[-top_k:][::-1]
    return [(class_names[int(index)], float(probs[index])) for index in top_indices]


def decode_prediction(label: str) -> Tuple[str, str]:
    if "___" not in label:
        return label, "Unknown Disease"
    plant, disease = label.split("___", maxsplit=1)
    disease = disease.replace("_", " ").strip()
    plant = plant.replace("_", " ").strip()
    return plant, disease


def generate_gradcam(
    model: Any,
    image_array: np.ndarray,
    output_path: Path,
    class_index: int | None = None,
    last_conv_layer_name: str | None = None,
) -> str | None:
    ensure_tensorflow()
    try:
        if last_conv_layer_name is None:
            for layer in reversed(model.layers):
                if len(getattr(layer, "output_shape", [])) == 4:
                    last_conv_layer_name = layer.name
                    break
        if last_conv_layer_name is None:
            return None

        grad_model = Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv_layer_name).output, model.output],
        )

        image_batch = np.expand_dims(image_array, axis=0).astype("float32")
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(image_batch)
            if class_index is None:
                class_index = int(tf.argmax(predictions[0]))
            target = predictions[:, class_index]

        grads = tape.gradient(target, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()

        heatmap = np.uint8(255 * heatmap)
        colormap = plt.get_cmap("jet")
        colored_heatmap = colormap(heatmap)[:, :, :3]
        colored_heatmap = tf.image.resize(colored_heatmap, IMAGE_SIZE).numpy()
        overlay = np.clip((0.55 * image_array) + (0.45 * colored_heatmap), 0, 1)

        plt.figure(figsize=(6, 6))
        plt.imshow(overlay)
        plt.axis("off")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=220, bbox_inches="tight", pad_inches=0)
        plt.close()
        return str(output_path)
    except Exception:
        return None
