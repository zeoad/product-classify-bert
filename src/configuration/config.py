from pathlib import Path

# 项目根目录：src/configuration/config.py -> 上溯两级
ROOT_DIR = Path(__file__).resolve().parents[2]


class Config:
    # 数据与模型路径
    RAW_DATA_DIR = ROOT_DIR / "数据集"
    PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
    PRE_TRAINED_DIR = ROOT_DIR / "模型"
    MODELS_DIR = ROOT_DIR / "models"
    LOGS_DIR = ROOT_DIR / "logs"

    # 预处理参数
    SEQ_LEN = 128
    NUM_CLASSES = 30

    # 训练超参数
    BATCH_SIZE = 64
    LEARNING_RATE = 2e-5
    EPOCHS = 10


config = Config()
