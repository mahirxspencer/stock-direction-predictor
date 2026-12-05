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
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from . import config
from .data_loader import download_stock_data
from .features import add_features, get_feature_columns
from .models import build_models
from .study import finish_study, parse_study_args, run_tickers
from .validation import (
    BOOTSTRAP_ROUNDS,
    BOOTSTRAP_SEED,
    MIN_TEST_ROWS,
    MIN_TRAIN_ROWS,
    Fold,
    cluster_bootstrap,
)


def run_walk_forward(
    feature_df: pd.DataFrame, folds: list[Fold], ticker: str
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    """Fit every model on each fold and collect its out-of-sample predictions."""
    feature_columns = get_feature_columns()
    rows: dict[str, list[dict[str, Any]]] = {}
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
            rows.setdefault(model_name, [])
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


def _cluster_bootstrap_auc_ci(
    rows: list[dict[str, Any]],
    y: np.ndarray,
    scores: np.ndarray,
    rounds: int = BOOTSTRAP_ROUNDS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, float | None]:
    """Calendar-block interval for the pooled AUC."""
    return cluster_bootstrap(rows, lambda index: _auc(y[index], scores[index]), rounds, seed)


def _cluster_bootstrap_delta_ci(
    rows: list[dict[str, Any]],
    model_correct: np.ndarray,
    baseline_correct: np.ndarray,
    rounds: int = BOOTSTRAP_ROUNDS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, float | None]:
    """Calendar-block interval for accuracy minus baseline accuracy.

    The comparison is paired inside a row (both calls are scored on the same
    day), so resampling blocks keeps that pairing.
    """
    return cluster_bootstrap(
        rows,
        lambda index: float(
            model_correct[index].mean() - baseline_correct[index].mean()
        ),
        rounds,
        seed,
    )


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

    summary = _empty_summary()
    summary.update(
        {
            "n": len(rows),
            "accuracy": accuracy,
            "baseline_accuracy": baseline_accuracy,
            "accuracy_delta": accuracy - baseline_accuracy,
            "accuracy_delta_ci95": [delta_low, delta_high],
            "auc": auc,
            "auc_ci95": [auc_low, auc_high],
            # Mean predicted P(up) against the observed up-rate: when the first
            # is far above the second, a fixed 0.5 threshold over-predicts up
            # and the accuracy gap is calibration, not a worse ranking.
            "mean_probability": None if scores is None else float(scores.mean()),
            "up_rate": float(y.mean()),
            "mcnemar_p": p_value,
            "verdict": verdict,
        }
    )
    return summary


def _build_feature_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Features known at each day, with the next-day direction as the label."""
    return add_features(raw_df).dropna(subset=["target"]).reset_index(drop=True)


def run_study(
    tickers: list[str],
    start: str,
    end: str,
    train_months: int = 36,
    test_months: int = 6,
    step_months: int = 6,
) -> dict[str, Any]:
    """Run the study across tickers and return the pooled report."""
    runs, errors = run_tickers(
        tickers,
        start,
        end,
        train_months,
        test_months,
        step_months,
        download=download_stock_data,
        build_frame=_build_feature_frame,
        run_fold=run_walk_forward,
    )

    pooled: dict[str, list[dict[str, Any]]] = {name: [] for name in config.MODEL_NAMES}
    per_ticker: dict[str, Any] = {}
    folds_per_ticker: dict[str, int] = {}

    for run in runs:
        folds_per_ticker[run.ticker] = len(run.folds)
        per_ticker[run.ticker] = {
            "folds": len(run.folds),
            "skipped": run.skipped,
            "models": {
                name: summarize(model_rows) for name, model_rows in run.rows.items()
            },
        }
        for name, model_rows in run.rows.items():
            pooled.setdefault(name, []).extend(model_rows)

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
    return parse_study_args("Walk-forward validation of the direction models.", argv)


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

    return finish_study(report, config.walkforward_path(), print_report)


if __name__ == "__main__":
    raise SystemExit(main())
