import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import src.data_loader as data_loader
from src import config, storage
from src.features import get_feature_columns

APP_PATH = str(config.ROOT_DIR / "app" / "streamlit_app.py")


@pytest.fixture
def fake_market(artifacts, monkeypatch):
    """Deterministic OHLCV feed; 'BADTICKER' simulates a delisted symbol.

    Depends on ``artifacts`` so the download cache and every report write land
    in a temp directory instead of the real project tree.
    """

    def _download(ticker, start=None, end=None, **kwargs):
        if ticker == "BADTICKER":
            raise ValueError("No price data returned for BADTICKER.")
        rows = 400
        rng = np.random.default_rng(3)
        close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, rows)))
        # yfinance shape: dates in a named index, prices in the columns.
        dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=rows, name="Date")
        return pd.DataFrame(
            {
                "Open": close * 1.001,
                "High": close * 1.01,
                "Low": close * 0.99,
                "Close": close,
                "Volume": rng.integers(1_000_000, 5_000_000, rows).astype(float),
            },
            index=dates,
        )

    monkeypatch.setattr(data_loader.yf, "download", _download)
    return _download


def _run() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=60).run()


def test_dashboard_renders_without_exceptions(fake_market):
    app = _run()

    assert not app.exception
    assert len(app.metric) >= 3
    notes = " ".join(note.value for note in app.info)
    assert "8 tickers and 18 folds" in notes
    assert "no next-day directional signal" in notes
    assert "not a trading signal" in notes


def test_empty_ticker_shows_warning(fake_market):
    app = _run().text_input[0].set_value("").run()

    assert not app.exception
    assert any("Enter a ticker symbol" in warning.value for warning in app.warning)


def test_bad_ticker_is_reported_in_the_ui(fake_market):
    app = _run().text_input[0].set_value("BADTICKER").run()

    assert not app.exception
    assert any("Could not load data" in error.value for error in app.error)


def test_training_failure_is_caught(fake_market):
    app = _run().text_input[0].set_value("BADTICKER").run()
    app = app.button[0].click().run()

    assert not app.exception
    assert any("Training failed" in error.value for error in app.error)


def test_training_success_path_writes_ticker_artifacts(fake_market):
    app = _run().button[0].click().run()

    assert not app.exception
    assert any("Training complete" in message.value for message in app.success)
    assert config.summary_path("AAPL").exists()
    assert (config.figure_dir("AAPL") / "random_forest_confusion_matrix.png").exists()
    assert config.model_path("AAPL", "random_forest").exists()


class _UpModel:
    def predict(self, X):  # noqa: N803 - sklearn signature
        return np.array([1])

    def predict_proba(self, X):  # noqa: N803 - sklearn signature
        return np.array([[0.4, 0.6]])


def test_dashboard_warns_when_the_saved_model_is_stale(fake_market):
    storage.atomic_joblib_dump(
        {
            "model": _UpModel(),
            "feature_columns": get_feature_columns(),
            "ticker": "AAPL",
            "data_through": "2020-01-02",
            "trained_at": "2020-01-03T00:00:00+00:00",
        },
        config.model_path("AAPL", "random_forest"),
    )

    app = _run()

    assert not app.exception
    assert any("trained on data through 2020-01-02" in warning.value for warning in app.warning)
    assert any("Retrain" in warning.value for warning in app.warning)


def test_dashboard_reports_the_training_window_of_a_current_model(fake_market):
    app = _run().button[0].click().run()

    assert not app.exception
    captions = [caption.value for caption in app.caption]
    assert any("Model trained on data through" in caption for caption in captions)
    assert any("These metrics come from a model trained on data through" in c for c in captions)
    assert any("Single chronological split on one ticker" in c for c in captions)
    assert not any("days past that" in warning.value for warning in app.warning)


def test_dashboard_still_scores_a_bundle_without_provenance(fake_market):
    storage.atomic_joblib_dump(
        {"model": _UpModel(), "feature_columns": get_feature_columns(), "ticker": "AAPL"},
        config.model_path("AAPL", "random_forest"),
    )

    app = _run()

    assert not app.exception
    assert any(metric.value == "UP" for metric in app.metric)
    assert any("does not record its training window" in c.value for c in app.caption)
    assert not app.warning
