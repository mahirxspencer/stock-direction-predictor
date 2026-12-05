import json
import math

import numpy as np
import pandas as pd
import pytest

import src.magnitude as mag
import src.study as study
from src import config, validation


def _varying(ohlcv, rows: int = 700, seed: int = 11) -> pd.DataFrame:
    """OHLCV whose daily range changes, so volatility has something to predict.

    The shared fixture holds high and low at fixed multiples of the close, which
    makes Parkinson volatility constant and every fold degenerate.
    """
    raw = ohlcv(rows)
    rng = np.random.default_rng(seed)
    spread = rng.uniform(0.004, 0.03, len(raw))
    raw["high"] = raw["close"] * (1 + spread)
    raw["low"] = raw["close"] * (1 - spread)
    return raw


def test_parkinson_volatility_matches_the_formula():
    high = pd.Series([110.0])
    low = pd.Series([100.0])

    expected = math.sqrt(math.log(1.1) ** 2 / (4 * math.log(2)))

    assert mag.parkinson_volatility(high, low).iloc[0] == pytest.approx(expected)


def test_target_is_the_next_days_log_volatility(ohlcv):
    raw = _varying(ohlcv, rows=80)
    frame = mag.build_magnitude_frame(raw)

    prices = raw.sort_values("date").reset_index(drop=True)
    log_volatility = np.log(mag.parkinson_volatility(prices["high"], prices["low"]))

    for position in range(3):
        row = frame.iloc[position]
        day = int(prices.index[prices["date"] == row["date"]][0])
        assert row["magnitude"] == pytest.approx(log_volatility.iloc[day + 1])

    assert frame["date"].max() == prices["date"].iloc[-2]


def test_features_do_not_change_when_future_prices_change(ohlcv):
    raw = _varying(ohlcv, rows=120)
    frame = mag.build_magnitude_frame(raw)
    target_row = frame.iloc[40]

    changed = raw.copy()
    later = changed["date"] > target_row["date"]
    changed.loc[later, "high"] *= 1.5
    changed.loc[later, "low"] *= 0.5

    rebuilt = mag.build_magnitude_frame(changed)
    rebuilt_row = rebuilt[rebuilt["date"] == target_row["date"]].iloc[0]

    for column in mag.model_features():
        assert rebuilt_row[column] == pytest.approx(target_row[column])


def test_baselines_are_trailing_averages_of_the_same_proxy(ohlcv):
    raw = _varying(ohlcv, rows=120)
    frame = mag.build_magnitude_frame(raw)

    prices = raw.sort_values("date").reset_index(drop=True)
    log_volatility = np.log(mag.parkinson_volatility(prices["high"], prices["low"]))

    row = frame.iloc[80]
    day = int(prices.index[prices["date"] == row["date"]][0])

    assert row["range_vol_1"] == pytest.approx(log_volatility.iloc[day])
    assert row["persistence"] == pytest.approx(row["range_vol_1"])
    assert row["range_vol_ma_5"] == pytest.approx(
        log_volatility.iloc[day - 4 : day + 1].mean()
    )
    assert row["mean_5"] == pytest.approx(row["range_vol_ma_5"])
    assert row["mean_20"] == pytest.approx(
        log_volatility.iloc[day - 19 : day + 1].mean()
    )


def test_the_models_are_given_the_rolling_range_columns():
    assert set(mag.MAGNITUDE_FEATURES) <= set(mag.model_features())
    assert mag.model_features()[-3:] == list(mag.MAGNITUDE_FEATURES)


def test_spearman_is_one_for_a_monotone_relationship():
    actual = np.array([1.0, 2.0, 3.0, 4.0])

    assert mag._spearman(actual, actual * 10) == pytest.approx(1.0)
    assert mag._spearman(actual, np.ones(4)) is None


def _rows(
    truth: np.ndarray,
    predictions: dict[str, np.ndarray],
    baselines: dict[str, np.ndarray],
    ticker: str = "AAA",
) -> list[dict]:
    return [
        {
            "ticker": ticker,
            "fold": 1,
            "test_start": "2020-01-01",
            "date": f"2020-01-{index + 1:02d}",
            "y_true": float(truth[index]),
            **{
                f"pred_{name}": float(values[index])
                for name, values in predictions.items()
            },
            **{
                f"base_{name}": float(values[index])
                for name, values in baselines.items()
            },
        }
        for index in range(len(truth))
    ]


def test_summarize_reports_a_perfect_forecast():
    truth = np.linspace(-4.0, -2.0, 40)
    rows = _rows(
        truth,
        {"ridge": truth},
        {"mean_20": truth - 0.5, "mean_5": truth - 0.5, "persistence": truth - 1.0},
    )

    summary = mag.summarize_predictor(rows, "pred_ridge")

    assert summary["n"] == 40
    assert summary["mae"] == 0.0
    assert summary["rank_mean"] == pytest.approx(1.0)
    assert summary["rank_range"] == [pytest.approx(1.0), pytest.approx(1.0)]

    comparison = mag.compare_with_baseline(rows, "pred_ridge", "mean_20")

    assert comparison["mae_improvement"] == pytest.approx(0.5)
    # A constant shift preserves the ranking, so this is an error win only.
    assert comparison["rank_windows_better"] == "0/1"
    assert comparison["verdict"].startswith("lower error")


def test_compare_reports_a_rank_win_inside_the_window():
    truth = np.linspace(-4.0, -2.0, 40)
    rows = _rows(
        truth,
        {"ridge": truth},
        {"mean_20": -truth, "mean_5": -truth, "persistence": -truth},
    )

    comparison = mag.compare_with_baseline(rows, "pred_ridge", "mean_20")

    assert comparison["rank_windows_better"] == "1/1"
    assert comparison["rank_gain_mean"] == pytest.approx(2.0)


def test_rank_skill_is_measured_within_each_test_window():
    """Ticker and fold levels must not be mistaken for day-level timing skill.

    A forecast that is constant inside each window, but separated between a
    quiet ticker and a volatile one and between a quiet fold and a volatile one,
    has a perfect pooled rank correlation and no within-window skill at all.
    """
    rows = []
    for ticker, level in (("AAA", 0.0), ("BBB", 10.0)):
        # The forecast knows each window's level but nothing inside it. The old
        # within-ticker pooled statistic scored this 0.379; the window mean
        # must score it as no skill at all.
        for fold, fold_level, month in ((1, 0.0, 1), (2, 5.0, 7)):
            for index in range(20):
                rows.append(
                    {
                        "ticker": ticker,
                        "fold": fold,
                        "test_start": "2020-01-01" if fold == 1 else "2020-07-01",
                        "date": f"2020-{month:02d}-{index + 1:02d}",
                        "y_true": level + fold_level + index,
                        "pred_ridge": level + fold_level,
                        "base_mean_5": level + fold_level,
                    }
                )

    summary = mag.summarize_predictor(rows, "pred_ridge")

    assert summary["rank_mean"] is None
    assert summary["windows"] == 0
    assert summary["rank_pooled"] is not None
    assert summary["per_ticker"]["AAA"]["rank_mean"] is None
    assert summary["per_ticker"]["BBB"]["rank_mean"] is None


def test_summary_of_no_rows_keeps_the_shape():
    summary = mag.summarize_predictor([], "pred_ridge")

    assert summary["n"] == 0
    assert summary["mae_ci95"] == [None, None]
    assert summary["rank_range"] == [None, None]
    assert summary["per_ticker"] == {}

    comparison = mag.compare_with_baseline([], "pred_ridge", "mean_20")

    assert comparison["verdict"] == "no out-of-sample predictions"


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        ([0.01, 0.02], "lower error than mean_5"),
        ([-0.02, -0.01], "higher error than mean_5"),
        ([-0.01, 0.02], "no error difference from mean_5"),
        ([None, None], "no error difference from mean_5"),
    ],
)
def test_comparison_verdict_covers_every_combination(interval, expected):
    assert mag._comparison_verdict(interval, "mean_5") == expected


def test_embargo_drops_the_last_training_row(artifacts, ohlcv, monkeypatch):
    frame = mag.build_magnitude_frame(_varying(ohlcv, rows=400))
    folds = validation.build_folds(frame["date"], train_months=12, test_months=3, step_months=3)
    seen: list[int] = []

    class _Recorder:
        def fit(self, X, y):  # noqa: N803 - sklearn signature
            seen.append(int(X.index.max()))
            return self

        def predict(self, X):  # noqa: N803 - sklearn signature
            return np.zeros(len(X), dtype=float)

    monkeypatch.setattr(mag, "build_regressors", lambda: {"stub": _Recorder()})

    mag.run_walk_forward(frame, folds, "AAA")

    fold = folds[0]
    train_rows = frame[
        (frame["date"] >= fold.train_start) & (frame["date"] < fold.train_end)
    ]
    assert seen[0] == train_rows.index[-2]


def test_cli_writes_a_strict_json_report(artifacts, ohlcv, monkeypatch):
    monkeypatch.setattr(
        mag, "download_stock_data", lambda ticker, start, end: _varying(ohlcv, rows=700)
    )

    exit_code = mag.main(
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
        config.magnitude_path().read_text(),
        parse_constant=lambda value: (_ for _ in ()).throw(AssertionError(value)),
    )
    assert report["tickers"] == ["AAA"]
    assert report["folds_per_ticker"]["AAA"] >= 1
    assert report["predictors"]["ridge"]["n"] > 0
    assert report["predictors"]["mean_5"]["n"] > 0
    assert set(report["comparisons"]["ridge"]) == set(mag.BASELINES)
    assert report["comparisons"]["ridge"]["mean_5"]["verdict"]
    assert report["per_ticker"]["AAA"]["predictors"]["mean_5"]["rank_mean"] is not None
    assert len(report["test_windows"]) == report["folds_per_ticker"]["AAA"]
    assert set(report["test_windows"][0]["predictors"]) == set(report["predictors"])


def test_cli_exits_two_without_writing_when_no_fold_is_usable(
    artifacts, ohlcv, monkeypatch
):
    monkeypatch.setattr(
        mag, "download_stock_data", lambda ticker, start, end: _varying(ohlcv, rows=120)
    )

    exit_code = mag.main(["--tickers", "AAA", "--start", "2020-01-01", "--end", "2021-01-01"])

    assert exit_code == 2
    assert not config.magnitude_path().exists()


def test_cli_names_an_invalid_ticker_instead_of_a_generic_failure(artifacts, capsys):
    exit_code = mag.main(
        ["--tickers", "BAD TICKER", "--start", "2020-01-01", "--end", "2021-01-01"]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "BAD TICKER" in captured.err
    assert "Invalid ticker" in captured.err


def test_cli_reports_a_write_failure_without_a_traceback(
    artifacts, ohlcv, monkeypatch, capsys
):
    monkeypatch.setattr(
        mag, "download_stock_data", lambda ticker, start, end: _varying(ohlcv, rows=700)
    )

    def _unwritable(path, payload):
        raise OSError("disk full")

    monkeypatch.setattr(study.storage, "atomic_write_json", _unwritable)

    exit_code = mag.main(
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
