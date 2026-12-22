from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    # Directories
    ROOT_DIR: Path = ROOT_DIR
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
    RAW_DATA_DIR: Path = Path(os.getenv("RAW_DATA_DIR", ROOT_DIR / "data" / "raw"))
    PROCESSED_DATA_DIR: Path = Path(
        os.getenv("PROCESSED_DATA_DIR", ROOT_DIR / "data" / "processed")
    )
    PRETRAINED_DIR: Path = Path(
        os.getenv("PRETRAINED_DIR", ROOT_DIR / "pretrained" / "bert-base-chinese")
    )
    MODELS_DIR: Path = Path(os.getenv("MODELS_DIR", ROOT_DIR / "models"))
    LOGS_DIR: Path = Path(os.getenv("LOGS_DIR", ROOT_DIR / "logs"))

    # Artifact filenames
    BEST_MODEL_FILE: str = "model.pt"
    CHECKPOINT_FILE: str = "checkpoint.pt"
    LABEL_MAP_FILE: str = "id2label.json"
    METRICS_FILE: str = "eval_metrics.json"

    # Data & tokenization (dataset max char length is 60, p99 is 47)
    SEQ_LEN: int = int(os.getenv("SEQ_LEN", "64"))
    NUM_CLASSES: int = int(os.getenv("NUM_CLASSES", "30"))
    VAL_RATIO: float = 0.1
    TEST_RATIO: float = 0.1
    SEED: int = 42

    # Training hyperparameters
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "64"))
    EVAL_BATCH_SIZE: int = int(os.getenv("EVAL_BATCH_SIZE", "128"))
    EPOCHS: int = int(os.getenv("EPOCHS", "10"))
    LEARNING_RATE: float = float(os.getenv("LEARNING_RATE", "2e-5"))
    CLASSIFIER_LR: float = float(os.getenv("CLASSIFIER_LR", "1e-4"))
    WEIGHT_DECAY: float = float(os.getenv("WEIGHT_DECAY", "0.01"))
    WARMUP_RATIO: float = float(os.getenv("WARMUP_RATIO", "0.1"))
    MAX_GRAD_NORM: float = float(os.getenv("MAX_GRAD_NORM", "1.0"))
    DROPOUT: float = float(os.getenv("DROPOUT", "0.1"))
    POOLING: str = os.getenv("POOLING", "cls")  # "cls" or "mean"
    USE_CLASS_WEIGHTS: bool = os.getenv("USE_CLASS_WEIGHTS", "false").lower() == "true"
    EARLY_STOP_PATIENCE: int = int(os.getenv("EARLY_STOP_PATIENCE", "3"))
    EARLY_STOP_MONITOR: str = os.getenv("EARLY_STOP_MONITOR", "f1")  # "f1" or "loss"
    NUM_WORKERS: int = int(os.getenv("NUM_WORKERS", "0"))

    # Serving
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))
    DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", "3"))


config = Config()
