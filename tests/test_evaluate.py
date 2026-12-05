import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import config
from src.evaluate import compute_metrics, save_evaluation, save_strategy_chart


class _StubModel:
    """Minimal estimator: returns fixed predictions and probabilities."""

    def __init__(self, predictions, probabilities=None):
        self._predictions = np.asarray(predictions)
        self._probabilities = probabilities

    def predict(self, X):  # noqa: N803 - sklearn signature
        return self._predictions

    def predict_proba(self, X):  # noqa: N803 - sklearn signature
        probability = np.asarray(self._probabilities)
        return np.column_stack([1 - probability, probability])


def _reject_constant(value):
    raise AssertionError(f"non-standard JSON constant: {value}")


def test_metrics_and_artifacts(artifacts):
    model = _StubModel([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])

    metrics, y_pred = compute_metrics(model, None, np.array([0, 1, 0, 1]))
    save_evaluation(metrics, y_pred, np.array([0, 1, 0, 1]), "random_forest", "AAA")

    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert config.metrics_path("AAA", "random_forest").exists()
    assert (config.figure_dir("AAA") / "random_forest_confusion_matrix.png").exists()
    assert plt.get_fignums() == []


def test_single_class_split_stores_null_roc_auc(artifacts):
    model = _StubModel([1, 1, 1], [0.6, 0.7, 0.8])

    metrics, y_pred = compute_metrics(model, None, np.array([1, 1, 1]))
    save_evaluation(metrics, y_pred, np.array([1, 1, 1]), "random_forest", "AAA")

    assert metrics["roc_auc"] is None
    payload = json.loads(
        config.metrics_path("AAA", "random_forest").read_text(),
        parse_constant=_reject_constant,
    )
    assert payload["roc_auc"] is None
    assert (config.figure_dir("AAA") / "random_forest_confusion_matrix.png").exists()
    assert plt.get_fignums() == []


def test_all_wrong_predictions_do_not_divide_by_zero(artifacts):
    model = _StubModel([1, 1, 1, 1], [0.9, 0.9, 0.9, 0.9])

    metrics, _ = compute_metrics(model, None, np.array([0, 0, 0, 0]))

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["roc_auc"] is None


def test_compute_metrics_writes_nothing(artifacts):
    model = _StubModel([0, 1], [0.2, 0.8])

    metrics, y_pred = compute_metrics(model, None, np.array([0, 1]))

    assert metrics["accuracy"] == 1.0
    assert len(y_pred) == 2
    assert not config.metrics_path("AAA", "random_forest").exists()
    assert not config.figure_dir("AAA").exists()
    assert plt.get_fignums() == []


def test_strategy_chart_requires_date_and_close(artifacts):
    with pytest.raises(ValueError, match="date"):
        save_strategy_chart(pd.DataFrame({"close": [1.0, 2.0]}), np.array([1, 0]), "rf", "AAA")


def test_strategy_chart_is_written_and_closed(artifacts, ohlcv):
    frame = ohlcv(30).iloc[:10]

    save_strategy_chart(frame, np.ones(len(frame), dtype=int), "rf", "AAA")

    assert (config.figure_dir("AAA") / "rf_strategy_comparison.png").exists()
    assert plt.get_fignums() == []
