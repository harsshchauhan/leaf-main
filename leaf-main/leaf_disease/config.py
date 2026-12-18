from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainConfig:
    data_dir: Path
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 1e-4
    embedding_dim: int = 128
    artifacts_dir: Path = Path("artifacts")
    num_workers: int = 0
    backbone: str = "efficientnet_b0"
    use_pretrained: bool = True
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    tta_runs: int = 5
    temperature_init: float = 1.0


CNN_MODEL_NAME = "cnn_model.pt"
CLASS_NAMES_NAME = "class_names.json"
PROTOTYPES_NAME = "few_shot_prototypes.pt"
MODEL_META_NAME = "model_metadata.json"
