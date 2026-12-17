import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
ARTIFACT_DIR = Path(os.getenv("MODEL_ARTIFACT_DIR", BASE_DIR / "artifacts"))
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
HISTORY_LIMIT = int(os.getenv("HISTORY_LIMIT", "500"))
MODEL_NAME = os.getenv("MODEL_NAME", "predictive-maintenance-classifier")
