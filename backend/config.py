import os
from pathlib import Path

BASE_DIR = Path(__file__).parent


class Settings:
    UPLOAD_DIR: str = str(BASE_DIR / "uploads")
    MODELS_DIR: str = str(BASE_DIR / "models")
    MAX_FILE_SIZE: int = 100 * 1024 * 1024  # 100 MB
    CV_FOLDS: int = 5
    N_ITER: int = 20
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42
    MAX_CATEGORICAL_CARDINALITY: int = 50
    MAX_FEATURES_KBEST: int = 30


settings = Settings()

os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.MODELS_DIR, exist_ok=True)
