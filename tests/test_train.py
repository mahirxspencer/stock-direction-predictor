import json

import numpy as np
import pandas as pd
import pytest

import src.train as train_module
from src import config, storage


def _fake_download(*frames):
    """Patch helper: return frames by ticker, in the order given."""
    by_ticker = dict(frames)

    def _download(ticker, start, end):
        return by_ticker[ticker].copy()

    return _download


def _reject_constant(value):
    raise AssertionError(f"non-standard JSON constant: {value}")


def test_artifacts_are_namespaced_by_ticker(artifacts, ohlcv, monkeypatch):
    monkeypatch.setattr(
        train_module,
        "download_stock_data",
        _fake_download(("AAA", ohlcv(320, seed=1)), ("BBB", ohlcv(320, seed=2, drift=-0.0004))),
    )

    train_module.train_models("AAA", "2022-01-01", "2024-01-01")
    aaa_summary = config.summary_path("AAA").read_bytes()
    aaa_metrics = config.metrics_path("AAA", "random_forest").read_bytes()
    aaa_figure_path = config.figure_dir("AAA") / "random_forest_confusion_matrix.png"
    aaa_figure = aaa_figure_path.read_bytes()

    train_module.train_models("BBB", "2022-01-01", "2024-01-01")

    assert config.summary_path("AAA").read_bytes() == aaa_summary
    assert config.metrics_path("AAA", "random_forest").read_bytes() == aaa_metrics
    assert aaa_figure_path.read_bytes() == aaa_figure
    assert config.summary_path("BBB").exists()
    assert (config.figure_dir("BBB") / "random_forest_confusion_matrix.png").exists()
    assert config.model_path("AAA", "random_forest").exists()
    assert config.model_path("BBB", "random_forest").exists()
    assert json.loads(config.summary_path("AAA").read_text())["ticker"] == "AAA"
    assert not (config.REPORT_DIR / "random_forest_metrics.json").exists()


def test_summary_and_metrics_are_strict_json(artifacts, ohlcv, monkeypatch):
    monkeypatch.setattr(train_module, "download_stock_data", _fake_download(("AAA", ohlcv(320))))
    train_module.train_models("AAA", "2022-01-01", "2024-01-01")

    paths = [config.summary_path("AAA")] + [
        config.metrics_path("AAA", name) for name in config.MODEL_NAMES
    ]
    for path in paths:
        json.loads(path.read_text(), parse_constant=_reject_constant)


def test_no_temp_files_are_left_behind(artifacts, ohlcv, monkeypatch):
    monkeypatch.setattr(train_module, "download_stock_data", _fake_download(("AAA", ohlcv(320))))
    train_module.train_models("AAA", "2022-01-01", "2024-01-01")

    assert not list(config.MODEL_DIR.glob("*.tmp"))
    assert not list(config.REPORT_DIR.rglob("*.tmp"))


def test_too_few_rows_raises_a_clear_error(artifacts, ohlcv, monkeypatch):
    monkeypatch.setattr(train_module, "download_stock_data", _fake_download(("TINY", ohlcv(60))))

    with pytest.raises(ValueError, match="usable rows"):
        train_module.train_models("TINY", "2022-01-01", "2024-01-01")

    assert not config.summary_path("TINY").exists()


def test_constant_target_raises_an_actionable_error(artifacts, monkeypatch):
    rows = 320
    close = 100 + np.arange(rows) * 0.5
    frame = pd.DataFrame(
        {
            "date": pd.bdate_range("2022-01-03", periods=rows),
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.full(rows, 2_000_000.0),
        }
    )
    monkeypatch.setattr(
        train_module, "download_stock_data", _fake_download(("MONOTONE", frame))
    )

    with pytest.raises(ValueError, match="only one price direction"):
        train_module.train_models("MONOTONE", "2022-01-01", "2024-01-01")

    assert not config.summary_path("MONOTONE").exists()


def test_single_class_test_split_trains_and_reports_null_auc(artifacts, ohlcv, monkeypatch):
    frame = ohlcv(400, seed=5)
    rising = np.linspace(frame["close"].iloc[299], frame["close"].iloc[299] * 1.4, 100)
    frame.loc[300:, "close"] = rising
    frame.loc[300:, "open"] = rising
    frame.loc[300:, "high"] = rising * 1.01
    frame.loc[300:, "low"] = rising * 0.99

    monkeypatch.setattr(train_module, "download_stock_data", _fake_download(("ONEUP", frame)))

    summary = train_module.train_models("ONEUP", "2022-01-01", "2024-01-01")

    assert summary["models"]
    for metrics in summary["models"].values():
        assert metrics["roc_auc"] is None
    json.loads(config.summary_path("ONEUP").read_text(), parse_constant=_reject_constant)


def test_invalid_ticker_is_rejected(artifacts, ohlcv, monkeypatch):
    monkeypatch.setattr(train_module, "download_stock_data", _fake_download(("X", ohlcv(320))))

    with pytest.raises(ValueError, match="Invalid ticker"):
        train_module.train_models("../../PWNED", "2022-01-01", "2024-01-01")


def test_reversed_dates_are_rejected(artifacts, ohlcv, monkeypatch):
    monkeypatch.setattr(train_module, "download_stock_data", _fake_download(("AAA", ohlcv(320))))

    with pytest.raises(ValueError, match="must be before"):
        train_module.train_models("AAA", "2024-01-01", "2022-01-01")


def test_chronological_split_preserves_order(ohlcv):
    frame = ohlcv(100)

    train_df, test_df = train_module.chronological_split(frame, 0.8)

    assert len(train_df) == 80
    assert len(test_df) == 20
    assert train_df["date"].max() < test_df["date"].min()
    assert pd.concat([train_df, test_df])["date"].is_monotonic_increasing


@pytest.mark.parametrize("train_size", [0, 1, -0.1, 1.5])
def test_chronological_split_rejects_bad_sizes(ohlcv, train_size):
    with pytest.raises(ValueError, match="train_size"):
        train_module.chronological_split(ohlcv(20), train_size)


def test_model_bundle_records_its_provenance(artifacts, ohlcv, monkeypatch):
    monkeypatch.setattr(train_module, "download_stock_data", _fake_download(("AAA", ohlcv(320))))

    summary = train_module.train_models("AAA", "2022-01-01", "2024-01-01")

    saved = storage.load_joblib(config.model_path("AAA", "random_forest"))
    processed = pd.read_csv(config.processed_path("AAA"))
    data_through = str(pd.Timestamp(processed["date"].max()).date())

    assert saved["ticker"] == "AAA"
    assert saved["feature_columns"] == train_module.get_feature_columns()
    assert saved["data_through"] == data_through
    assert pd.Timestamp(saved["trained_at"]).tzinfo is not None
    assert summary["data_through"] == data_through
    assert summary["trained_at"] == saved["trained_at"]


def test_a_failed_model_leaves_no_partial_artifacts(artifacts, ohlcv, monkeypatch):
    class _Boom:
        def fit(self, X, y):  # noqa: N803 - sklearn signature
            raise RuntimeError("boom")

    real_build_models = train_module.build_models

    def _broken_models():
        models = real_build_models()
        models["random_forest"] = _Boom()
        return models

    monkeypatch.setattr(train_module, "download_stock_data", _fake_download(("AAA", ohlcv(320))))
    monkeypatch.setattr(train_module, "build_models", _broken_models)

    with pytest.raises(RuntimeError, match="boom"):
        train_module.train_models("AAA", "2022-01-01", "2024-01-01")

    assert not config.summary_path("AAA").exists()
    assert not list(config.MODEL_DIR.glob("AAA*"))
    assert not config.metrics_path("AAA", "logistic_regression").exists()
    assert not (config.figure_dir("AAA") / "logistic_regression_confusion_matrix.png").exists()


def test_a_failed_evaluation_leaves_no_partial_artifacts(artifacts, ohlcv, monkeypatch):
    real_compute = train_module.compute_metrics
    calls = {"count": 0}

    def _flaky(model, X_test, y_test):  # noqa: N803 - sklearn-shaped arguments
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("metrics boom")
        return real_compute(model, X_test, y_test)

    monkeypatch.setattr(train_module, "download_stock_data", _fake_download(("AAA", ohlcv(320))))
    monkeypatch.setattr(train_module, "compute_metrics", _flaky)

    with pytest.raises(RuntimeError, match="metrics boom"):
        train_module.train_models("AAA", "2022-01-01", "2024-01-01")

    assert not config.summary_path("AAA").exists()
    assert not list(config.MODEL_DIR.glob("AAA*"))
    assert not config.metrics_path("AAA", "logistic_regression").exists()
    assert not (config.figure_dir("AAA") / "logistic_regression_confusion_matrix.png").exists()
