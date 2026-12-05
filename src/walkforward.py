"""Walk-forward validation: is there any out-of-sample signal?

Every fold trains on one contiguous window and tests on the next, non-overlapping
block, so no row is ever both trained on and scored. Predictions from all folds
and tickers are then pooled before scoring. Pooling is the point: a single
47-row test set cannot tell 0.62 from 0.60, but a few thousand out-of-sample
rows can at least rule out an edge large enough to trade.

The question this answers is narrow and honest: does the model rank next-day
direction better than chance, across many periods and tickers?
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pandas as pd

from . import config, storage
from .data_loader import download_stock_data
from .features import add_features, get_feature_columns
from .models import build_models

DEFAULT_TICKERS = ("AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "JPM", "XOM", "JNJ")
MIN_TRAIN_ROWS = 100
MIN_TEST_ROWS = 20
BOOTSTRAP_ROUNDS = 1000
BOOTSTRAP_SEED = 42


@dataclass(frozen=True)
class Fold:
    """One train/test window; the end dates are exclusive."""

    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def build_folds(
    dates: pd.Series | pd.DatetimeIndex,
    train_months: int = 36,
    test_months: int = 6,
    step_months: int = 6,
) -> list[Fold]:
    """Rolling windows over the observed dates, oldest first."""
    if train_months <= 0 or test_months <= 0 or step_months <= 0:
        raise ValueError("train_months, test_months and step_months must be positive.")
    if step_months < test_months:
        raise ValueError(
            f"step_months ({step_months}) must be at least test_months ({test_months}); "
            "otherwise test windows overlap and rows are counted twice."
        )

    first = pd.Timestamp(dates.min()).normalize()
    last = pd.Timestamp(dates.max()).normalize()
    after_last = last + pd.Timedelta(days=1)

    folds: list[Fold] = []
    train_start = first
    while True:
        train_end = train_start + pd.DateOffset(months=train_months)
        if train_end > after_last:
            break
        test_end = min(train_end + pd.DateOffset(months=test_months), after_last)
        folds.append(
            Fold(
                train_start=train_start,
                train_end=train_end,
                test_start=train_end,
                test_end=test_end,
            )
        )
        train_start = train_start + pd.DateOffset(months=step_months)
    return folds


def run_walk_forward(
    feature_df: pd.DataFrame, folds: list[Fold], ticker: str
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """Fit every model on each fold and collect its out-of-sample predictions."""
    feature_columns = get_feature_columns()
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in build_models()}
    skipped: list[str] = []

    for index, fold in enumerate(folds, start=1):
        train = feature_df[
            (feature_df["date"] >= fold.train_start) & (feature_df["date"] < fold.train_end)
        ]
        test = feature_df[
            (feature_df["date"] >= fold.test_start) & (feature_df["date"] < fold.test_end)
        ]
        if len(train) < MIN_TRAIN_ROWS or len(test) < MIN_TEST_ROWS:
            skipped.append(
                f"fold {index}: {len(train)} train / {len(test)} test rows, below the minimum"
            )
            continue

        # The last training row's label is the first test-window close, so it is
        # dropped rather than leaking the answer into the training set.
        train = train.iloc[:-1]
        y_train = train["target"].astype(int)
        if y_train.nunique() < 2:
            skipped.append(f"fold {index}: training window contains one price direction")
            continue

        y_test = test["target"].astype(int).to_numpy()
        baseline = int(y_train.mode().iloc[0])

        for model_name, model in build_models().items():
            model.fit(train[feature_columns], y_train)
            predictions = np.asarray(model.predict(test[feature_columns]), dtype=int)
            probabilities = (
                np.asarray(model.predict_proba(test[feature_columns])[:, 1], dtype=float)
                if hasattr(model, "predict_proba")
                else [None] * len(test)
            )
            for row_date, truth, prediction, probability in zip(
                test["date"], y_test, predictions, probabilities, strict=False
            ):
                rows[model_name].append(
                    {
                        "ticker": ticker,
                        "fold": index,
                        "test_start": str(fold.test_start.date()),
                        "date": str(pd.Timestamp(row_date).date()),
                        "y_true": int(truth),
                        "y_pred": int(prediction),
                        "y_proba": None if probability is None else float(probability),
                        "baseline": baseline,
                    }
                )

    return rows, skipped


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged, matching the way sklearn scores ROC AUC."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    ordered = values[order]
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and ordered[end + 1] == ordered[start]:
            end += 1
        if end > start:
            ranks[order[start : end + 1]] = (start + end + 2) / 2.0
        start = end + 1
    return ranks


def _auc(y: np.ndarray, scores: np.ndarray) -> float | None:
    """Rank-based ROC AUC, or ``None`` when only one class is present."""
    positives = y == 1
    n_pos = int(positives.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(scores)
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _bootstrap_auc_ci(
    y: np.ndarray,
    scores: np.ndarray,
    rounds: int = BOOTSTRAP_ROUNDS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, float | None]:
    """Percentile bootstrap over rows, used when rows carry no cluster labels."""
    generator = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(rounds):
        sample = generator.integers(0, len(y), len(y))
        y_sample = y[sample]
        if len(np.unique(y_sample)) < 2:
            continue
        auc = _auc(y_sample, scores[sample])
        if auc is not None:
            values.append(auc)
    if not values:
        return None, None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def _fold_groups(rows: list[dict[str, Any]]) -> list[np.ndarray]:
    """Row indices grouped by calendar test window, the units that are resampled.

    Clustering by (ticker, fold) would treat two simultaneous folds as
    independent evidence, but on a given day every ticker moves with the same
    market, so the block that has to be resampled is the period, not the pair.
    """
    clusters: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        key = str(row.get("test_start") or row.get("fold", ""))
        clusters.setdefault(key, []).append(index)
    return [np.array(indices, dtype=int) for indices in clusters.values()]


def _cluster_bootstrap_auc_ci(
    rows: list[dict[str, Any]],
    y: np.ndarray,
    scores: np.ndarray,
    rounds: int = BOOTSTRAP_ROUNDS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, float | None]:
    """Resample whole folds, not individual days.

    Daily rows inside a fold are serially dependent, so an ordinary bootstrap
    pretends there is more independent evidence than there is and reports an
    interval that is too narrow. Resampling the fold clusters keeps each block
    intact and is the interval used for the verdict.
    """
    groups = _fold_groups(rows)
    if len(groups) < 2:
        return _bootstrap_auc_ci(y, scores, rounds, seed)

    generator = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(rounds):
        chosen = generator.integers(0, len(groups), len(groups))
        sample = np.concatenate([groups[position] for position in chosen])
        y_sample = y[sample]
        if len(np.unique(y_sample)) < 2:
            continue
        auc = _auc(y_sample, scores[sample])
        if auc is not None:
            values.append(auc)
    if not values:
        return None, None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def _cluster_bootstrap_delta_ci(
    rows: list[dict[str, Any]],
    model_correct: np.ndarray,
    baseline_correct: np.ndarray,
    rounds: int = BOOTSTRAP_ROUNDS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, float | None]:
    """Fold-cluster interval for accuracy minus baseline accuracy.

    The comparison is paired inside a row (both calls are scored on the same
    day), so resampling clusters keeps that pairing.
    """
    groups = _fold_groups(rows)
    if len(groups) < 2:
        return None, None

    generator = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(rounds):
        chosen = generator.integers(0, len(groups), len(groups))
        sample = np.concatenate([groups[position] for position in chosen])
        values.append(
            float(model_correct[sample].mean() - baseline_correct[sample].mean())
        )
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def _mcnemar_p(model_correct: np.ndarray, baseline_correct: np.ndarray) -> float:
    """Two-sided McNemar test with continuity correction, comparing paired calls."""
    model_only = int(np.sum(model_correct & ~baseline_correct))
    baseline_only = int(np.sum(~model_correct & baseline_correct))
    if model_only + baseline_only == 0:
        return 1.0
    chi_squared = (abs(model_only - baseline_only) - 1) ** 2 / (model_only + baseline_only)
    return float(math.erfc(math.sqrt(max(chi_squared, 0.0) / 2.0)))


def _empty_summary() -> dict[str, Any]:
    """The summary shape with nothing measured, so printers need no special case."""
    return {
        "n": 0,
        "accuracy": None,
        "baseline_accuracy": None,
        "accuracy_delta": None,
        "accuracy_delta_ci95": [None, None],
        "auc": None,
        "auc_ci95": [None, None],
        "mean_probability": None,
        "up_rate": None,
        "mcnemar_p": None,
        "verdict": "no out-of-sample predictions",
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool out-of-sample rows into one accuracy/AUC verdict."""
    if not rows:
        return _empty_summary()

    y = np.array([row["y_true"] for row in rows], dtype=int)
    prediction = np.array([row["y_pred"] for row in rows], dtype=int)
    baseline = np.array([row["baseline"] for row in rows], dtype=int)
    probabilities = [row["y_proba"] for row in rows]
    scores = (
        None
        if any(value is None for value in probabilities)
        else np.array(probabilities, dtype=float)
    )

    accuracy = float((prediction == y).mean())
    baseline_accuracy = float((baseline == y).mean())
    auc = None if scores is None else _auc(y, scores)
    if auc is None or scores is None:
        auc_low, auc_high = None, None
    else:
        auc_low, auc_high = _cluster_bootstrap_auc_ci(rows, y, scores)
    delta_low, delta_high = _cluster_bootstrap_delta_ci(rows, prediction == y, baseline == y)
    p_value = _mcnemar_p(prediction == y, baseline == y)

    verdict = "no evidence of an edge"
    if auc_low is not None and auc_low > 0.5:
        verdict = "possible edge (AUC interval above 0.5)"
    elif p_value < 0.05 and accuracy > baseline_accuracy:
        verdict = "possible edge (beats the baseline, McNemar p < 0.05)"

    return {
        "n": len(rows),
        "accuracy": accuracy,
        "baseline_accuracy": baseline_accuracy,
        "accuracy_delta": accuracy - baseline_accuracy,
        "accuracy_delta_ci95": [delta_low, delta_high],
        "auc": auc,
        "auc_ci95": [auc_low, auc_high],
        # Mean predicted P(up) against the observed up-rate: when the first is
        # far above the second, a fixed 0.5 threshold over-predicts up and the
        # accuracy gap is calibration, not a worse ranking.
        "mean_probability": None if scores is None else float(scores.mean()),
        "up_rate": float(y.mean()),
        "mcnemar_p": p_value,
        "verdict": verdict,
    }


def run_study(
    tickers: list[str],
    start: str,
    end: str,
    train_months: int = 36,
    test_months: int = 6,
    step_months: int = 6,
) -> dict[str, Any]:
    """Run the study across tickers and return the pooled report."""
    pooled: dict[str, list[dict[str, Any]]] = {name: [] for name in build_models()}
    per_ticker: dict[str, Any] = {}
    folds_per_ticker: dict[str, int] = {}
    errors: dict[str, str] = {}

    for requested in tickers:
        try:
            ticker = storage.normalize_ticker(requested)
            raw_df = download_stock_data(ticker, start, end)
            feature_df = add_features(raw_df).dropna(subset=["target"]).reset_index(drop=True)
        except (ValueError, FileNotFoundError, OSError) as exc:
            errors[requested] = str(exc)
            continue

        folds = build_folds(feature_df["date"], train_months, test_months, step_months)
        folds_per_ticker[ticker] = len(folds)
        rows, skipped = run_walk_forward(feature_df, folds, ticker)
        per_ticker[ticker] = {
            "folds": len(folds),
            "skipped": skipped,
            "models": {name: summarize(model_rows) for name, model_rows in rows.items()},
        }
        for name, model_rows in rows.items():
            pooled[name].extend(model_rows)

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
        "pooled": {name: summarize(model_rows) for name, model_rows in pooled.items()},
        "per_ticker": per_ticker,
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _fmt_interval(interval: list[float | None]) -> str:
    low, high = interval
    return "n/a" if low is None or high is None else f"[{low:.3f}, {high:.3f}]"


def print_report(report: dict[str, Any]) -> None:
    """Print the pooled table and the per-ticker spread."""
    print(
        f"Walk-forward validation {report['start']} .. {report['end']}: "
        f"{report['train_months']}m train / {report['test_months']}m test, "
        f"step {report['step_months']}m"
    )
    print(f"Tickers: {', '.join(report['tickers'])}")
    if report["errors"]:
        for ticker, message in report["errors"].items():
            print(f"  skipped {ticker}: {message}")
    print()
    header = (
        f"{'model':22}{'rows':>7}{'acc':>8}{'base':>8}{'AUC':>8}"
        f"  {'95% CI':<17}{'McNemar p':>11}  verdict"
    )
    print(header)
    print("-" * len(header))
    for name, summary in report["pooled"].items():
        print(
            f"{name:22}{summary['n']:>7}{_fmt(summary['accuracy']):>8}"
            f"{_fmt(summary['baseline_accuracy']):>8}{_fmt(summary['auc']):>8}  "
            f"{_fmt_interval(summary['auc_ci95']):<17}"
            f"{_fmt(summary['mcnemar_p']):>11}  {summary['verdict']}"
        )

    print()
    print("Accuracy minus baseline, fold-cluster 95% CI:")
    for name, summary in report["pooled"].items():
        print(
            f"  {name:22}{_fmt(summary['accuracy_delta'])} "
            f"{_fmt_interval(summary['accuracy_delta_ci95'])}"
        )

    print()
    print("Per-ticker AUC (out of sample):")
    for ticker, result in report["per_ticker"].items():
        parts = [
            f"{name.split('_')[0]}={_fmt(model['auc'])}"
            for name, model in result["models"].items()
        ]
        print(f"  {ticker:6} folds={result['folds']:<3} " + "  ".join(parts))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Walk-forward validation of the direction models."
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

    if sum(summary["n"] for summary in report["pooled"].values()) == 0:
        print(
            "error: no out-of-sample predictions were produced; use a longer range "
            "or a frame with more price history.",
            file=sys.stderr,
        )
        return 2

    output_path = config.walkforward_path()
    storage.atomic_write_json(output_path, report)
    print_report(report)
    print()
    print(f"Report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
