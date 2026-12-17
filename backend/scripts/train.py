"""Train three classifiers on the UCI AI4I predictive-maintenance data.

The downloader is deliberately optional: in an offline first-run, sklearn's
breast-cancer dataset provides a compatible local smoke-test fallback.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from app.config import DATA_DIR, MODEL_NAME

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
FEATURES = ["air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min", "product_type"]
logger = logging.getLogger(__name__)


def _normalize_ai4i(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, str]:
    mapping = {
        "Air temperature [K]": "air_temperature_k", "Process temperature [K]": "process_temperature_k",
        "Rotational speed [rpm]": "rotational_speed_rpm", "Torque [Nm]": "torque_nm",
        "Tool wear [min]": "tool_wear_min", "Type": "product_type", "Machine failure": "target",
    }
    data = raw.rename(columns=mapping)
    return data[FEATURES], data["target"].astype(int), "UCI AI4I 2020 Predictive Maintenance"


def _fallback_data() -> tuple[pd.DataFrame, pd.Series, str]:
    source = load_breast_cancer(as_frame=True)
    frame = source.frame
    x = pd.DataFrame({
        "air_temperature_k": 280 + frame["mean radius"],
        "process_temperature_k": 290 + frame["mean texture"],
        "rotational_speed_rpm": 1000 + frame["mean perimeter"] * 5,
        "torque_nm": frame["mean area"] / 10,
        "tool_wear_min": frame["mean smoothness"] * 1000,
        "product_type": np.where(frame["mean compactness"] > frame["mean compactness"].median(), "H", "M"),
    })
    return x, (1 - source.target).astype(int), "sklearn breast_cancer fallback (offline)"


def load_dataset(data_dir: Path = DATA_DIR, allow_download: bool = True) -> tuple[pd.DataFrame, pd.Series, str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "ai4i2020.csv"
    if os.getenv("DATASET_MODE") == "fallback":
        return _fallback_data()
    try:
        if not path.exists() and allow_download:
            urlretrieve(UCI_URL, path)
        if path.exists():
            return _normalize_ai4i(pd.read_csv(path))
    except (OSError, URLError, ValueError, pd.errors.ParserError) as exc:
        if os.getenv("DATASET_MODE") == "ai4i":
            raise
        logger.warning("dataset_download_or_parse_failed; using offline fallback: %s", exc)
    if os.getenv("DATASET_MODE") == "ai4i":
        raise FileNotFoundError("AI4I required; enable ALLOW_DATA_DOWNLOAD or provide cached CSV")
    return _fallback_data()


def make_pipeline(model: object) -> Pipeline:
    numeric = FEATURES[:-1]
    preprocessor = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["product_type"]),
    ])
    return Pipeline([("preprocessor", preprocessor), ("classifier", model)])


def score_model(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, object]:
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, predictions, average="binary", zero_division=0)
    return {"accuracy": round(float(accuracy_score(y_test, predictions)), 6), "precision": round(float(precision), 6),
            "recall": round(float(recall), 6), "f1_score": round(float(f1), 6),
            "pr_auc": round(float(average_precision_score(y_test, probabilities)), 6),
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 6),
            "confusion_matrix": confusion_matrix(y_test, predictions).tolist()}


def train_and_save(artifact_dir: Path, enable_mlflow: bool = True) -> dict[str, object]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    x, y, dataset_name = load_dataset(allow_download=os.getenv("ALLOW_DATA_DOWNLOAD", "false").lower() == "true")
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)
    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
    }
    results: dict[str, dict[str, object]] = {}
    fitted: dict[str, Pipeline] = {}
    for name, estimator in candidates.items():
        pipeline = make_pipeline(estimator)
        fit_params = {"classifier__sample_weight": compute_sample_weight("balanced", y_train)} if name == "gradient_boosting" else {}
        pipeline.fit(x_train, y_train, **fit_params)
        fitted[name] = pipeline
        results[name] = score_model(pipeline, x_test, y_test)
    winner = max(results, key=lambda item: float(results[item]["f1_score"]))
    version = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    metadata = {"model_name": MODEL_NAME, "version": version, "algorithm": winner, "dataset": dataset_name,
                "trained_at": datetime.now(UTC).isoformat(), "features": FEATURES,
                "evaluation": results[winner], "experiments": results}
    joblib.dump(fitted[winner], artifact_dir / "best_model.joblib")
    version_dir = artifact_dir / "versions" / version
    version_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[winner], version_dir / "model.joblib")
    (version_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (artifact_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if enable_mlflow:
        try:
            import mlflow
            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"file:{artifact_dir / 'mlruns'}"))
            mlflow.set_experiment("modelops-predictive-maintenance")
            for name, metrics in results.items():
                with mlflow.start_run(run_name=name):
                    mlflow.log_params({"algorithm": name, "dataset": dataset_name, "random_state": 42})
                    mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
                    if name == winner:
                        mlflow.sklearn.log_model(
                            fitted[name],
                            name="model",
                            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_PICKLE,
                        )
        except Exception as exc:  # noqa: BLE001 - tracking must not prevent local artifact creation
            logger.warning("MLflow tracking skipped: %s", exc)
    return metadata


if __name__ == "__main__":
    print(json.dumps(train_and_save(Path(os.getenv("MODEL_ARTIFACT_DIR", "artifacts"))), indent=2))
