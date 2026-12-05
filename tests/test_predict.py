import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.predict as predict_module
from src import config, storage
from src.features import get_feature_columns

ROOT = Path(__file__).resolve().parents[1]


class _StubModel:
    def predict(self, X):  # noqa: N803 - sklearn signature
        return np.array([1])

    def predict_proba(self, X):  # noqa: N803 - sklearn signature
        return np.array([[0.4, 0.6]])


def _save_model(ticker: str = "AAA", model_name: str = "random_forest") -> None:
    storage.atomic_joblib_dump(
        {
            "model": _StubModel(),
            "feature_columns": get_feature_columns(),
            "ticker": ticker,
        },
        config.model_path(ticker, model_name),
    )


def test_missing_model_raises_friendly_error(artifacts):
    with pytest.raises(FileNotFoundError, match="Train it first"):
        predict_module.predict_latest("AAA")


def test_short_history_raises_clear_error(artifacts, ohlcv, monkeypatch):
    _save_model()
    monkeypatch.setattr(predict_module, "download_stock_data", lambda t, s, e: ohlcv(10))

    with pytest.raises(ValueError, match="Not enough recent price history"):
        predict_module.predict_latest("AAA")


def test_prediction_returns_bundle(artifacts, ohlcv, monkeypatch):
    _save_model()
    monkeypatch.setattr(predict_module, "download_stock_data", lambda t, s, e: ohlcv(320))

    result = predict_module.predict_latest("AAA")

    assert result["ticker"] == "AAA"
    assert result["prediction"] == 1
    assert result["label"] == "UP"
    assert result["probability_up"] == pytest.approx(0.6)
    assert result["date"]


def test_model_expecting_unknown_features_raises(artifacts, ohlcv, monkeypatch):
    storage.atomic_joblib_dump(
        {"model": _StubModel(), "feature_columns": ["not_a_real_feature"], "ticker": "AAA"},
        config.model_path("AAA", "random_forest"),
    )
    monkeypatch.setattr(predict_module, "download_stock_data", lambda t, s, e: ohlcv(320))

    with pytest.raises(ValueError, match="Retrain"):
        predict_module.predict_latest("AAA")


def test_cli_missing_model_exits_two_without_traceback():
    result = subprocess.run(
        [sys.executable, "-m", "src.predict", "--ticker", "NOPE"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "Train it first" in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_rejects_path_traversal_ticker():
    result = subprocess.run(
        [sys.executable, "-m", "src.predict", "--ticker", "../../evil"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "Invalid ticker" in result.stderr
    assert "Traceback" not in result.stderr


def test_train_cli_rejects_reversed_dates():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train",
            "--ticker",
            "AAPL",
            "--start",
            "2025-01-01",
            "--end",
            "2024-01-01",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "must be before" in result.stderr
    assert "Traceback" not in result.stderr


def test_freshness_flags_a_model_trained_before_the_scored_data():
    freshness = predict_module.model_freshness(
        {"data_through": "2024-12-30"}, pd.Timestamp("2026-12-03")
    )

    assert freshness["known"] is True
    assert freshness["trained_through"] == "2024-12-30"
    assert freshness["latest_date"] == "2026-12-03"
    assert freshness["lag_days"] == 703
    assert freshness["stale"] is True


def test_freshness_accepts_a_model_trained_through_the_scored_data():
    freshness = predict_module.model_freshness({"data_through": "2026-12-03"}, "2026-12-03")

    assert freshness["stale"] is False
    assert freshness["lag_days"] == 0


def test_freshness_survives_a_model_without_provenance():
    freshness = predict_module.model_freshness({}, "2026-12-03")

    assert freshness["known"] is False
    assert freshness["stale"] is False
    assert freshness["lag_days"] is None
    assert freshness["trained_through"] is None


def test_freshness_does_not_flag_scoring_data_older_than_training():
    freshness = predict_module.model_freshness({"data_through": "2025-01-01"}, "2024-06-28")

    assert freshness["stale"] is False
    assert freshness["lag_days"] < 0


def test_freshness_handles_timezone_aware_input():
    freshness = predict_module.model_freshness(
        {"data_through": "2024-12-30"}, pd.Timestamp("2026-12-03", tz="UTC")
    )

    assert freshness["known"] is True
    assert freshness["lag_days"] == 703
    assert freshness["stale"] is True


def test_freshness_treats_unreadable_provenance_as_unknown():
    freshness = predict_module.model_freshness({"data_through": "not-a-date"}, "2026-12-03")

    assert freshness["known"] is False
    assert freshness["stale"] is False
    assert freshness["lag_days"] is None


def test_cli_warns_when_the_model_is_stale(artifacts, ohlcv, monkeypatch, capsys):
    storage.atomic_joblib_dump(
        {
            "model": _StubModel(),
            "feature_columns": get_feature_columns(),
            "ticker": "AAA",
            "data_through": "2020-01-02",
        },
        config.model_path("AAA", "random_forest"),
    )
    monkeypatch.setattr(predict_module, "download_stock_data", lambda t, s, e: ohlcv(320))

    predict_module.predict_latest("AAA")

    captured = capsys.readouterr()
    assert "trained on data through 2020-01-02" in captured.err
    assert "Retrain" in captured.err
