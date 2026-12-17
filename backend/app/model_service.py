"""Model loading, inference, and local artifact management."""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import joblib
import pandas as pd

from app.config import ARTIFACT_DIR
from app.schemas import PredictionInput, PredictionOutput

logger = logging.getLogger(__name__)


class ModelService:
    def __init__(self, artifact_dir: Path = ARTIFACT_DIR) -> None:
        self.artifact_dir = artifact_dir
        self.model: Any | None = None
        self.metadata: dict[str, Any] = {}

    @property
    def model_path(self) -> Path:
        return self.artifact_dir / "best_model.joblib"

    @property
    def metadata_path(self) -> Path:
        return self.artifact_dir / "model_metadata.json"

    def load(self) -> None:
        if not self.model_path.exists() or not self.metadata_path.exists():
            from scripts.train import train_and_save
            logger.info("model_artifact_missing", extra={"artifact_dir": str(self.artifact_dir)})
            train_and_save(self.artifact_dir, enable_mlflow=False)
        self.model = joblib.load(self.model_path)
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        logger.info("model_loaded", extra={"version": self.metadata.get("version")})

    def predict(self, item: PredictionInput) -> PredictionOutput:
        if self.model is None:
            self.load()
        frame = pd.DataFrame([item.model_dump()])
        probability = float(self.model.predict_proba(frame)[0][1])
        predicted = int(self.model.predict(frame)[0])
        return PredictionOutput(
            prediction=predicted,
            label="machine_failure" if predicted else "normal_operation",
            failure_probability=round(probability, 6),
            model_version=self.metadata["version"],
            request_id=str(uuid4()),
        )

    def info(self) -> dict[str, Any]:
        return {
            "name": self.metadata.get("model_name"),
            "algorithm": self.metadata.get("algorithm"),
            "version": self.metadata.get("version"),
            "trained_at": self.metadata.get("trained_at"),
            "features": self.metadata.get("features", []),
        }

    def evaluation(self) -> dict[str, Any]:
        return self.metadata.get("evaluation", {})

    def versions(self) -> list[dict[str, Any]]:
        versions_file = self.artifact_dir / "versions.json"
        if versions_file.exists():
            return json.loads(versions_file.read_text(encoding="utf-8"))
        return [{**self.info(), "stage": "Production"}]

    def record_version(self) -> None:
        versions_file = self.artifact_dir / "versions.json"
        versions = json.loads(versions_file.read_text()) if versions_file.exists() else []
        entry = {**self.info(), "stage": "Production", "recorded_at": datetime.now(UTC).isoformat()}
        versions = [x for x in versions if x.get("version") != entry["version"]]
        versions.insert(0, entry)
        versions_file.write_text(json.dumps(versions[:20], indent=2), encoding="utf-8")
