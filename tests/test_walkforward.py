import json
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import src.study as study
import src.walkforward as wf
from src import config, validation
from src.features import add_features
from src.models import build_models


def _labelled(ohlcv, rows: int = 700, **kwargs) -> pd.DataFrame:
    raw = ohlcv(rows, **kwargs)
    return add_features(raw).dropna(subset=["target"]).reset_index(drop=True)


def _rows(y_true, y_pred, y_proba, baseline) -> list[dict]:
    return [
        {
            "y_true": int(truth),
            "y_pred": int(prediction),
            "y_proba": None if probability is None else float(probability),
            "baseline": int(base),
        }
        for truth, prediction, probability, base in zip(
            y_true, y_pred, y_proba, baseline, strict=True
        )
    ]


def test_the_registry_matches_the_configured_model_names():
    assert set(build_models()) == set(config.MODEL_NAMES)
    assert all(name for name, model in build_models().items())


def test_build_folds_are_ordered_disjoint_and_inside_the_data():
    dates = pd.bdate_range("2015-01-01", "2021-12-31")

    folds = validation.build_folds(pd.Series(dates), train_months=24, test_months=6, step_months=6)

    assert len(folds) >= 4
    assert folds[0].train_start == dates.min().normalize()
    for earlier, later in pairwise(folds):
        assert earlier.train_end == earlier.test_start
        assert earlier.test_end <= later.test_start
        assert earlier.train_start < earlier.train_end < earlier.test_end
    assert folds[-1].test_end <= dates.max() + pd.Timedelta(days=1)


def test_build_folds_rejects_non_positive_windows():
    dates = pd.bdate_range("2020-01-01", periods=20)

    with pytest.raises(ValueError, match="positive"):
        validation.build_folds(pd.Series(dates), train_months=0)


def test_build_folds_rejects_overlapping_test_windows():
    dates = pd.bdate_range("2015-01-01", "2021-12-31")

    with pytest.raises(ValueError, match="overlap"):
        validation.build_folds(pd.Series(dates), train_months=24, test_months=6, step_months=3)


def test_build_folds_returns_nothing_for_an_empty_date_series():
    assert validation.build_folds(pd.Series([], dtype="datetime64[ns]")) == []


def test_run_walk_forward_pools_only_out_of_sample_rows(artifacts, ohlcv):
    frame = _labelled(ohlcv, rows=700)
    folds = validation.build_folds(frame["date"], train_months=12, test_months=3, step_months=3)

    rows, skipped = wf.run_walk_forward(frame, folds, "AAA")

    assert skipped == []
    for model_name, model_rows in rows.items():
        assert model_rows, model_name
        assert all(row["y_pred"] in (0, 1) for row in model_rows)
        assert all(0.0 <= row["y_proba"] <= 1.0 for row in model_rows)
        assert len({row["date"] for row in model_rows}) == len(model_rows)
        for row in model_rows:
            fold = folds[row["fold"] - 1]
            assert fold.test_start <= pd.Timestamp(row["date"]) < fold.test_end
            assert row["test_start"] == str(fold.test_start.date())


def test_embargo_drops_the_last_training_row(artifacts, ohlcv, monkeypatch):
    frame = _labelled(ohlcv, rows=400)
    folds = validation.build_folds(frame["date"], train_months=12, test_months=3, step_months=3)
    seen: list[int] = []

    class _Recorder:
        def fit(self, X, y):  # noqa: N803 - sklearn signature
            seen.append(int(X.index.max()))
            return self

        def predict(self, X):  # noqa: N803 - sklearn signature
            return np.zeros(len(X), dtype=int)

    monkeypatch.setattr(wf, "build_models", lambda: {"stub": _Recorder()})

    wf.run_walk_forward(frame, folds, "AAA")

    fold = folds[0]
    train_rows = frame[
        (frame["date"] >= fold.train_start) & (frame["date"] < fold.train_end)
    ]
    assert seen[0] == train_rows.index[-2]


def test_summarize_detects_perfect_separation():
    truth = [0] * 10 + [1] * 10
    probabilities = [0.05 + 0.04 * step for step in range(10)] + [
        0.55 + 0.04 * step for step in range(10)
    ]
    rows = _rows(truth, truth, probabilities, [0] * 20)

    summary = wf.summarize(rows)

    assert summary["accuracy"] == 1.0
    assert summary["baseline_accuracy"] == 0.5
    assert summary["auc"] == 1.0
    assert summary["auc_ci95"][0] > 0.5
    assert summary["mcnemar_p"] < 0.05
    assert summary["verdict"].startswith("possible edge")


def test_summarize_finds_no_edge_when_the_model_just_predicts_the_baseline():
    truth = [0, 1] * 20
    rows = _rows(truth, [0] * 40, [0.5] * 40, [0] * 40)

    summary = wf.summarize(rows)

    assert summary["accuracy"] == summary["baseline_accuracy"]
    assert summary["mcnemar_p"] == 1.0
    assert summary["verdict"] == "no evidence of an edge"


def test_summarize_handles_rows_without_probabilities():
    truth = [0, 1, 0, 1]
    rows = _rows(truth, [0, 0, 1, 1], [None] * 4, [0] * 4)

    summary = wf.summarize(rows)

    assert summary["auc"] is None
    assert summary["auc_ci95"] == [None, None]


def test_summarize_of_no_rows_keeps_the_full_shape():
    summary = wf.summarize([])

    assert summary["n"] == 0
    assert summary["accuracy"] is None
    assert summary["auc_ci95"] == [None, None]
    assert summary["accuracy_delta_ci95"] == [None, None]
    assert summary["verdict"] == "no out-of-sample predictions"


def test_delta_interval_is_positive_when_the_model_beats_the_baseline():
    rows = []
    for fold in range(1, 6):
        for index in range(40):
            truth = index % 2
            rows.append(
                {
                    "ticker": "AAA",
                    "fold": fold,
                    "y_true": truth,
                    "y_pred": truth,
                    "y_proba": 0.5 + 0.4 * truth,
                    "baseline": 0,
                }
            )

    summary = wf.summarize(rows)

    assert summary["accuracy_delta"] == pytest.approx(0.5)
    assert summary["accuracy_delta_ci95"][0] > 0


def test_a_report_with_no_predictions_prints_instead_of_crashing():
    report = {
        "start": "2020-01-01",
        "end": "2020-06-01",
        "train_months": 36,
        "test_months": 6,
        "step_months": 6,
        "tickers": ["AAA"],
        "errors": {},
        "folds_per_ticker": {"AAA": 0},
        "pooled": {name: wf.summarize([]) for name in config.MODEL_NAMES},
        "per_ticker": {},
    }

    wf.print_report(report)


def test_simultaneous_folds_in_different_tickers_share_a_cluster():
    rows = [
        {"ticker": ticker, "fold": 1, "test_start": "2020-01-01", "y_true": 1}
        for ticker in ("AAA", "BBB")
    ]
    rows += [
        {"ticker": ticker, "fold": 2, "test_start": "2020-07-01", "y_true": 0}
        for ticker in ("AAA", "BBB")
    ]

    groups = validation.fold_groups(rows)

    assert len(groups) == 2
    assert sorted(len(group) for group in groups) == [2, 2]


def test_cluster_bootstrap_resamples_whole_folds():
    rows = []
    for fold in range(1, 6):
        for index in range(40):
            truth = index % 2
            rows.append(
                {
                    "ticker": "AAA",
                    "fold": fold,
                    "y_true": truth,
                    "y_pred": truth,
                    "y_proba": 0.5 + 0.4 * truth,
                    "baseline": 0,
                }
            )
    y = np.array([row["y_true"] for row in rows])
    scores = np.array([row["y_proba"] for row in rows])

    low, high = wf._cluster_bootstrap_auc_ci(rows, y, scores, rounds=200)

    assert low is not None and high is not None
    assert low <= wf._auc(y, scores) <= high


def test_mcnemar_p_matches_the_chi_square_approximation():
    model_correct = np.array([True] * 10)
    baseline_correct = np.array([False] * 10)

    assert wf._mcnemar_p(model_correct, baseline_correct) == pytest.approx(0.0044, abs=1e-3)
    assert wf._mcnemar_p(np.array([True, False]), np.array([True, False])) == 1.0


def test_auc_matches_sklearn_when_scores_tie():
    truth = np.array([0, 1, 0, 1, 1, 0])
    scores = np.array([0.2, 0.8, 0.2, 0.5, 0.9, 0.1])

    assert wf._auc(truth, scores) == pytest.approx(roc_auc_score(truth, scores))
    assert wf._auc(np.zeros(4, dtype=int), np.arange(4)) is None


def test_cli_writes_a_strict_json_report(artifacts, ohlcv, monkeypatch):
    monkeypatch.setattr(
        wf, "download_stock_data", lambda ticker, start, end: ohlcv(700, start="2019-01-01")
    )

    exit_code = wf.main(
        [
            "--tickers",
            "AAA",
            "--start",
            "2019-01-01",
            "--end",
            "2022-01-01",
            "--train-months",
            "12",
            "--test-months",
            "3",
            "--step-months",
            "3",
        ]
    )

    assert exit_code == 0
    report = json.loads(
        config.walkforward_path().read_text(),
        parse_constant=lambda value: (_ for _ in ()).throw(AssertionError(value)),
    )
    assert report["tickers"] == ["AAA"]
    assert report["folds_per_ticker"]["AAA"] >= 1
    assert report["pooled"]["random_forest"]["n"] > 0
    assert report["pooled"]["random_forest"]["verdict"]


def test_cli_exits_two_without_writing_when_no_fold_is_usable(artifacts, ohlcv, monkeypatch):
    monkeypatch.setattr(
        wf, "download_stock_data", lambda ticker, start, end: ohlcv(120, start="2020-01-01")
    )

    exit_code = wf.main(["--tickers", "AAA", "--start", "2020-01-01", "--end", "2021-01-01"])

    assert exit_code == 2
    assert not config.walkforward_path().exists()


def test_cli_explains_a_frame_with_no_usable_rows(artifacts, ohlcv, monkeypatch, capsys):
    # Feature engineering turns short history into an empty frame, so the fold
    # builder sees no dates at all; the CLI has to explain that, not raise.
    monkeypatch.setattr(
        wf, "download_stock_data", lambda ticker, start, end: ohlcv(20, start="2020-01-01")
    )

    exit_code = wf.main(["--tickers", "AAA", "--start", "2020-01-01", "--end", "2021-01-01"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "AAA" in captured.err
    assert "no usable rows" in captured.err
    assert not config.walkforward_path().exists()


def test_cli_names_an_invalid_ticker_instead_of_a_generic_failure(artifacts, capsys):
    exit_code = wf.main(
        ["--tickers", "BAD TICKER", "--start", "2020-01-01", "--end", "2021-01-01"]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "BAD TICKER" in captured.err
    assert "Invalid ticker" in captured.err


def test_cli_skips_a_ticker_that_cannot_download(artifacts, ohlcv, monkeypatch):
    def _download(ticker, start, end):
        if ticker == "BADTICKER":
            raise ValueError("No price data returned for BADTICKER.")
        return ohlcv(700, start="2019-01-01")

    monkeypatch.setattr(wf, "download_stock_data", _download)

    report = wf.run_study(
        ["BADTICKER", "AAA"], "2019-01-01", "2022-01-01", 12, 3, 3
    )

    assert report["errors"]["BADTICKER"]
    assert "AAA" in report["folds_per_ticker"]


def test_delta_interval_falls_back_to_row_resampling_without_block_labels():
    truth = [0, 1] * 20
    rows = _rows(truth, truth, [0.1, 0.9] * 20, [0] * 40)

    summary = wf.summarize(rows)

    assert summary["accuracy_delta_ci95"][0] is not None
    assert summary["accuracy_delta_ci95"][0] > 0


def test_cli_reports_a_top_level_error_without_a_traceback(
    artifacts, ohlcv, monkeypatch, capsys
):
    monkeypatch.setattr(
        wf, "download_stock_data", lambda ticker, start, end: ohlcv(700, start="2019-01-01")
    )

    exit_code = wf.main(
        [
            "--tickers",
            "AAA",
            "--start",
            "2019-01-01",
            "--end",
            "2022-01-01",
            "--train-months",
            "12",
            "--test-months",
            "6",
            "--step-months",
            "3",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "step_months" in captured.err
    assert "Traceback" not in captured.err


def test_cli_reports_a_write_failure_without_a_traceback(artifacts, ohlcv, monkeypatch, capsys):
    monkeypatch.setattr(
        wf, "download_stock_data", lambda ticker, start, end: ohlcv(700, start="2019-01-01")
    )

    def _unwritable(path, payload):
        raise OSError("disk full")

    monkeypatch.setattr(study.storage, "atomic_write_json", _unwritable)

    exit_code = wf.main(
        [
            "--tickers",
            "AAA",
            "--start",
            "2019-01-01",
            "--end",
            "2022-01-01",
            "--train-months",
            "12",
            "--test-months",
            "3",
            "--step-months",
            "3",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "could not write the report" in captured.err
    assert "Traceback" not in captured.err
