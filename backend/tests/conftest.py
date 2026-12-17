import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session", autouse=True)
def artifacts(tmp_path_factory):
    path = tmp_path_factory.mktemp("artifacts")
    os.environ["MODEL_ARTIFACT_DIR"] = str(path)
    os.environ["ALLOW_DATA_DOWNLOAD"] = "false"
    from scripts.train import train_and_save
    train_and_save(Path(path), enable_mlflow=False)
    from app import main
    main.service.artifact_dir = Path(path)
    main.service.model = None
    main.service.metadata = {}
    main.history.clear()
    yield path


@pytest.fixture()
def client(artifacts):
    from app.main import app
    with TestClient(app) as test_client:
        yield test_client
