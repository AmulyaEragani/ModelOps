from sklearn.linear_model import LogisticRegression

from scripts.train import FEATURES, load_dataset, make_pipeline, score_model


def test_offline_dataset_has_expected_schema(tmp_path):
    x, y, source = load_dataset(tmp_path, allow_download=False)
    assert list(x.columns) == FEATURES
    assert len(x) == len(y) and len(x) > 100
    assert source


def test_pipeline_trains_and_scores(tmp_path):
    x, y, _ = load_dataset(tmp_path, allow_download=False)
    pipeline = make_pipeline(LogisticRegression(max_iter=1000)).fit(x.iloc[:400], y.iloc[:400])
    metrics = score_model(pipeline, x.iloc[400:500], y.iloc[400:500])
    assert set(metrics) == {"accuracy", "precision", "recall", "f1_score", "pr_auc", "roc_auc", "confusion_matrix"}
    assert 0 <= metrics["accuracy"] <= 1
