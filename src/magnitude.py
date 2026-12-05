"""Is tomorrow's *size* predictable where its direction is not?

The direction study finds ROC AUC at chance. This companion study changes one
thing: the target is next-day Parkinson volatility, built from tomorrow's high
and low. Volatility clusters, so even a persistence rule has skill; the question
is whether the models can do better than a rolling average of the same proxy.

Three design choices matter for honesty:

* Rank skill is measured **inside each ticker's six-month test window** and then
  averaged over windows. Pooling days across tickers would reward a model for
  knowing JNJ is quieter than NVDA, and pooling across folds would reward it for
  knowing 2020 was volatile; neither is day-level timing skill.
* The models get the same rolling-range columns the baselines use, so a result
  that they cannot beat a five-day average is about their ability to improve on
  it, not about a feature they never saw.
* Only the error difference gets an interval. Rank win counts are descriptive.

Folds, embargo, pooling and calendar-block intervals are the direction study's,
so the two studies differ only in their target.
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import UTC, date, datetime
from statistics import mean
from typing import Any

import numpy as np
import pandas as pd

from . import config, storage
from .data_loader import download_stock_data
from .features import add_features, get_feature_columns
from .models import build_regressors
from .walkforward import (
    DEFAULT_TICKERS,
    MIN_TEST_ROWS,
    MIN_TRAIN_ROWS,
    Fold,
    build_folds,
    cluster_bootstrap,
)

TARGET = "magnitude"
# Rolling range volatility, added to the shared features so the models can
# express the persistence and averaging rules they are compared against.
MAGNITUDE_FEATURES = ("range_vol_1", "range_vol_ma_5", "range_vol_ma_20")
BASELINES = ("persistence", "mean_5", "mean_20")
# Parkinson's estimator is (ln(high/low))^2 / (4 ln 2) for variance, so the
# square root below is a daily volatility in the same units as the
# close-to-close volatility the features already carry.
PARKINSON_DENOMINATOR = 4.0 * math.log(2.0)


def model_features() -> list[str]:
    """The shared features plus the rolling-range columns the baselines use."""
    return [*get_feature_columns(), *MAGNITUDE_FEATURES]


def parkinson_volatility(high: pd.Series, low: pd.Series) -> pd.Series:
    """Range-based daily volatility, from the day's high and low only."""
    ratio = np.log(high.astype(float) / low.astype(float))
    return np.sqrt(ratio.pow(2) / PARKINSON_DENOMINATOR)


def build_magnitude_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Features known at day *t*, plus tomorrow's log volatility as the target.

    The target, the rolling columns and the baselines are built on the raw price
    sequence before the feature frame drops its warm-up rows, so a dropped row
    can never shift the target onto the wrong day. Logs keep the right-skewed
    volatility target from being dominated by a few crash days.
    """
    features = add_features(raw)

    prices = raw.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    volatility = parkinson_volatility(prices["high"], prices["low"])
    log_volatility = np.log(volatility.where(volatility > 0))

    trailing: dict[str, pd.Series] = {
        "range_vol_1": log_volatility,
        "range_vol_ma_5": log_volatility.rolling(5).mean(),
        "range_vol_ma_20": log_volatility.rolling(20).mean(),
        "magnitude": log_volatility.shift(-1),
    }
    for column, values in trailing.items():
        prices[column] = values

    merged = features.merge(
        prices[["date", *trailing]], on="date", how="left", validate="one_to_one"
    )
    # The baselines are the same columns under their rule names, so a model
    # given range_vol_ma_5 can reproduce mean_5 exactly if that is all it needs.
    merged["persistence"] = merged["range_vol_1"]
    merged["mean_5"] = merged["range_vol_ma_5"]
    merged["mean_20"] = merged["range_vol_ma_20"]

    return (
        merged.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=[*model_features(), TARGET, *BASELINES])
        .reset_index(drop=True)
    )


def run_walk_forward(
    frame: pd.DataFrame, folds: list[Fold], ticker: str
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fit every regressor on each fold and collect its out-of-sample calls.

    One record per scored day carries every model's prediction and every
    baseline, so a comparison is paired inside the row and no two lists can drift
    out of alignment.
    """
    feature_columns = model_features()
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []

    for index, fold in enumerate(folds, start=1):
        train = frame[
            (frame["date"] >= fold.train_start) & (frame["date"] < fold.train_end)
        ]
        test = frame[(frame["date"] >= fold.test_start) & (frame["date"] < fold.test_end)]
        if len(train) < MIN_TRAIN_ROWS or len(test) < MIN_TEST_ROWS:
            skipped.append(
                f"fold {index}: {len(train)} train / {len(test)} test rows, below the minimum"
            )
            continue

        # The last training row's target is the first test day's range, so it is
        # dropped rather than leaking the answer into the training set.
        train = train.iloc[:-1]
        if float(train[TARGET].std()) == 0.0:
            skipped.append(f"fold {index}: training window has a constant volatility")
            continue

        predictions: dict[str, np.ndarray] = {}
        for name, model in build_regressors().items():
            model.fit(train[feature_columns], train[TARGET])
            predictions[name] = np.asarray(model.predict(test[feature_columns]), dtype=float)

        for position, (_, row) in enumerate(test.iterrows()):
            record: dict[str, Any] = {
                "ticker": ticker,
                "fold": index,
                "test_start": str(fold.test_start.date()),
                "date": str(pd.Timestamp(row["date"]).date()),
                "y_true": float(row[TARGET]),
            }
            for name, values in predictions.items():
                record[f"pred_{name}"] = float(values[position])
            for baseline in BASELINES:
                record[f"base_{baseline}"] = float(row[baseline])
            rows.append(record)

    return rows, skipped


def _arrays(rows: list[dict[str, Any]], key: str) -> tuple[np.ndarray, np.ndarray]:
    actual = np.array([row["y_true"] for row in rows], dtype=float)
    predicted = np.array([row[key] for row in rows], dtype=float)
    return actual, predicted


def _spearman(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    """Rank correlation, ties averaged; ``None`` when either side is constant."""
    ranks_actual = pd.Series(actual).rank()
    ranks_predicted = pd.Series(predicted).rank()
    if ranks_actual.std() == 0 or ranks_predicted.std() == 0:
        return None
    return float(ranks_actual.corr(ranks_predicted))


def _groups(rows: list[dict[str, Any]]) -> dict[tuple[str, int], list[dict[str, Any]]]:
    """Rows grouped by (ticker, test window), the units rank skill is measured in."""
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["ticker"], int(row["fold"])), []).append(row)
    return grouped


def _window_ranks(
    groups: dict[tuple[str, int], list[dict[str, Any]]], key: str
) -> list[float]:
    ranks: list[float] = []
    for subset in groups.values():
        actual, predicted = _arrays(subset, key)
        rank = _spearman(actual, predicted)
        if rank is not None:
            ranks.append(rank)
    return ranks


def _rank_range(ranks: list[float]) -> list[float | None]:
    return [float(min(ranks)), float(max(ranks))] if ranks else [None, None]


def _ticker_summary(
    groups: dict[tuple[str, int], list[dict[str, Any]]], key: str, ticker: str
) -> dict[str, Any]:
    """One ticker's error and rank skill averaged over its test windows."""
    ticker_groups = {
        pair: subset for pair, subset in groups.items() if pair[0] == ticker
    }
    ticker_rows = [row for subset in ticker_groups.values() for row in subset]
    actual, predicted = _arrays(ticker_rows, key)
    ranks = _window_ranks(ticker_groups, key)
    return {
        "n": len(ticker_rows),
        "mae": float(np.abs(predicted - actual).mean()),
        "rank_mean": float(mean(ranks)) if ranks else None,
        "rank_range": _rank_range(ranks),
        "windows": len(ranks),
        # Deliberately kept: the pooled figure is the one that looks impressive
        # and is confounded by window level, so the report shows both.
        "rank_pooled": _spearman(actual, predicted),
    }


def _empty_predictor() -> dict[str, Any]:
    return {
        "n": 0,
        "mae": None,
        "mae_ci95": [None, None],
        "rank_mean": None,
        "rank_range": [None, None],
        "windows": 0,
        "rank_pooled": None,
        "per_ticker": {},
    }


def summarize_predictor(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Pool the error, but average rank skill over test windows."""
    if not rows:
        return _empty_predictor()

    actual, predicted = _arrays(rows, key)
    error = np.abs(predicted - actual)
    mae_low, mae_high = cluster_bootstrap(rows, lambda index: float(error[index].mean()))

    groups = _groups(rows)
    ranks = _window_ranks(groups, key)

    per_ticker = {
        ticker: _ticker_summary(groups, key, ticker)
        for ticker in sorted({ticker for ticker, _ in groups})
    }
    pooled_ranks = [
        stats["rank_pooled"]
        for stats in per_ticker.values()
        if stats["rank_pooled"] is not None
    ]

    return {
        "n": len(rows),
        "mae": float(error.mean()),
        "mae_ci95": [mae_low, mae_high],
        "rank_mean": float(mean(ranks)) if ranks else None,
        "rank_range": _rank_range(ranks),
        "windows": len(ranks),
        "rank_pooled": float(mean(pooled_ranks)) if pooled_ranks else None,
        "per_ticker": per_ticker,
    }


def _comparison_verdict(mae_interval: list[float | None], baseline: str) -> str:
    """Judge only the error difference; the rank counts are descriptive."""
    low, high = mae_interval
    if low is not None and low > 0:
        return f"lower error than {baseline}"
    if high is not None and high < 0:
        return f"higher error than {baseline}"
    return f"no error difference from {baseline}"


def compare_with_baseline(
    rows: list[dict[str, Any]], key: str, baseline: str
) -> dict[str, Any]:
    """Paired improvement over one baseline; positive means the model is closer.

    The error interval comes from resampling calendar blocks. The ranking side is
    reported as a mean over test windows and a count of windows improved, because
    a pooled rank correlation would be dominated by window and ticker levels.
    """
    if not rows:
        return {
            "baseline": baseline,
            "mae_improvement": None,
            "mae_improvement_ci95": [None, None],
            "mae_windows_better": "0/0",
            "rank_gain_mean": None,
            "rank_windows_better": "0/0",
            "verdict": "no out-of-sample predictions",
        }

    actual, predicted = _arrays(rows, key)
    _, reference = _arrays(rows, f"base_{baseline}")
    model_error = np.abs(predicted - actual)
    baseline_error = np.abs(reference - actual)

    improvement = float(baseline_error.mean() - model_error.mean())
    improvement_low, improvement_high = cluster_bootstrap(
        rows, lambda index: float(baseline_error[index].mean() - model_error[index].mean())
    )

    error_deltas: list[float] = []
    rank_deltas: list[float] = []
    for subset in _groups(rows).values():
        window_actual, window_predicted = _arrays(subset, key)
        _, window_reference = _arrays(subset, f"base_{baseline}")
        error_deltas.append(
            float(
                np.abs(window_reference - window_actual).mean()
                - np.abs(window_predicted - window_actual).mean()
            )
        )
        model_rho = _spearman(window_actual, window_predicted)
        baseline_rho = _spearman(window_actual, window_reference)
        if model_rho is not None and baseline_rho is not None:
            rank_deltas.append(model_rho - baseline_rho)

    better_mae = sum(1 for value in error_deltas if value > 0)
    better_rank = sum(1 for value in rank_deltas if value > 0)

    return {
        "baseline": baseline,
        "mae_improvement": improvement,
        "mae_improvement_ci95": [improvement_low, improvement_high],
        "mae_windows_better": f"{better_mae}/{len(error_deltas)}",
        "rank_gain_mean": float(mean(rank_deltas)) if rank_deltas else None,
        "rank_windows_better": f"{better_rank}/{len(rank_deltas)}",
        "verdict": _comparison_verdict([improvement_low, improvement_high], baseline),
    }


def _window_summary(subset: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Error and rank for one predictor inside one six-month test window."""
    actual, predicted = _arrays(subset, key)
    return {
        "n": len(subset),
        "mae": float(np.abs(predicted - actual).mean()),
        "rank": _spearman(actual, predicted),
    }


def run_study(
    tickers: list[str],
    start: str,
    end: str,
    train_months: int = 36,
    test_months: int = 6,
    step_months: int = 6,
) -> dict[str, Any]:
    """Run the magnitude study across tickers and return the report."""
    model_names = list(build_regressors())
    predictor_keys = {
        **{name: f"pred_{name}" for name in model_names},
        **{name: f"base_{name}" for name in BASELINES},
    }

    pooled_rows: list[dict[str, Any]] = []
    test_windows: list[dict[str, Any]] = []
    per_ticker: dict[str, Any] = {}
    folds_per_ticker: dict[str, int] = {}
    errors: dict[str, str] = {}

    for requested in tickers:
        try:
            ticker = storage.normalize_ticker(requested)
            raw_df = download_stock_data(ticker, start, end)
            frame = build_magnitude_frame(raw_df)
        except (ValueError, FileNotFoundError, OSError) as exc:
            errors[requested] = str(exc)
            continue

        folds = build_folds(frame["date"], train_months, test_months, step_months)
        folds_per_ticker[ticker] = len(folds)
        rows, skipped = run_walk_forward(frame, folds, ticker)
        ticker_groups = _groups(rows)
        for (window_ticker, fold), subset in sorted(ticker_groups.items()):
            test_windows.append(
                {
                    "ticker": window_ticker,
                    "fold": fold,
                    "test_start": subset[0]["test_start"],
                    "predictors": {
                        name: _window_summary(subset, key)
                        for name, key in predictor_keys.items()
                    },
                }
            )
        per_ticker[ticker] = {
            "folds": len(folds),
            "skipped": skipped,
            "predictors": {
                name: _ticker_summary(ticker_groups, key, ticker)
                for name, key in predictor_keys.items()
            }
            if rows
            else {},
        }
        pooled_rows.extend(rows)

    return {
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "start": start,
        "end": end,
        "train_months": train_months,
        "test_months": test_months,
        "step_months": step_months,
        "tickers": list(tickers),
        "folds_per_ticker": folds_per_ticker,
        "errors": errors,
        "target": "log Parkinson volatility of the next trading day",
        "predictors": {
            name: summarize_predictor(pooled_rows, key)
            for name, key in predictor_keys.items()
        },
        "comparisons": {
            name: {
                baseline: compare_with_baseline(
                    pooled_rows, f"pred_{name}", baseline
                )
                for baseline in BASELINES
            }
            for name in model_names
        },
        # Every win count quoted in the README can be rebuilt from these rows.
        "test_windows": test_windows,
        "per_ticker": per_ticker,
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _fmt_delta(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.4f}"


def _fmt_interval(interval: list[float | None]) -> str:
    low, high = interval
    return "n/a" if low is None or high is None else f"[{low:.3f}, {high:.3f}]"


def print_report(report: dict[str, Any]) -> None:
    """Print the predictor table, the baseline comparisons and the per-ticker spread."""
    print(
        f"Next-day magnitude {report['start']} .. {report['end']}: "
        f"{report['train_months']}m train / {report['test_months']}m test, "
        f"step {report['step_months']}m"
    )
    print(f"Tickers: {', '.join(report['tickers'])}")
    if report["errors"]:
        for ticker, message in report["errors"].items():
            print(f"  skipped {ticker}: {message}")
    print()
    header = (
        f"{'predictor':22}{'rows':>7}{'MAE':>8}  {'95% CI':<17}"
        f"{'rank mean':>10}  range"
    )
    print(header)
    print("-" * len(header))
    for name, summary in report["predictors"].items():
        low, high = summary["rank_range"]
        print(
            f"{name:22}{summary['n']:>7}{_fmt(summary['mae']):>8}  "
            f"{_fmt_interval(summary['mae_ci95']):<17}"
            f"{_fmt(summary['rank_mean']):>10}  [{_fmt(low)}, {_fmt(high)}]"
        )

    print()
    print("Improvement over each baseline (positive = the model is closer):")
    for name, comparisons in report["comparisons"].items():
        for baseline, comparison in comparisons.items():
            print(
                f"  {name:22}vs {baseline:12}"
                f"MAE {_fmt_delta(comparison['mae_improvement'])} "
                f"{_fmt_interval(comparison['mae_improvement_ci95'])} "
                f"better in {comparison['mae_windows_better']}  "
                f"rank {_fmt_delta(comparison['rank_gain_mean'])} "
                f"better in {comparison['rank_windows_better']}  "
                f"{comparison['verdict']}"
            )

    print()
    print("Per-ticker rank mean (out of sample, averaged over that ticker's windows):")
    for ticker, result in report["per_ticker"].items():
        parts = [
            f"{name.split('_')[0]}={_fmt(stats['rank_mean'])}"
            for name, stats in result["predictors"].items()
            if stats is not None
        ]
        print(f"  {ticker:6} folds={result['folds']:<3} " + "  ".join(parts))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure how predictable next-day magnitude is, out of sample."
    )
    parser.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS))
    parser.add_argument("--start", default="2015-01-01", help="First date to download")
    parser.add_argument("--end", default=str(date.today()), help="Last date to download")
    parser.add_argument("--train-months", type=int, default=36)
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument("--step-months", type=int, default=6)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = run_study(
            args.tickers,
            args.start,
            args.end,
            args.train_months,
            args.test_months,
            args.step_months,
        )
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not any(summary["n"] for summary in report["predictors"].values()):
        # Name the per-ticker reasons first: an invalid symbol should not read
        # as a date-range problem.
        for ticker, message in report["errors"].items():
            print(f"error: {ticker}: {message}", file=sys.stderr)
        print(
            "error: no out-of-sample predictions were produced; use a longer range "
            "or a frame with more price history.",
            file=sys.stderr,
        )
        return 2

    output_path = config.magnitude_path()
    try:
        storage.atomic_write_json(output_path, report)
    except OSError as exc:
        print(f"error: could not write the report: {exc}", file=sys.stderr)
        return 2

    print_report(report)
    print()
    print(f"Report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
