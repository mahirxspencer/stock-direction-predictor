"""Plumbing shared by the two walk-forward studies.

Both studies download one ticker at a time, build their own frame, roll the same
folds and record a per-ticker failure instead of aborting the run. That loop,
the CLI definition, the report header and the report-writing tail live here, so
error handling, exit codes and shared fields cannot drift between the direction
and magnitude commands.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from . import config, storage
from .validation import Fold, build_folds


@dataclass(frozen=True)
class TickerRun[RowsT]:
    """One ticker's folds and out-of-sample rows, as returned by a study."""

    ticker: str
    folds: list[Fold]
    rows: RowsT
    skipped: list[str]


def run_tickers[RowsT](
    tickers: list[str],
    start: str,
    end: str,
    train_months: int,
    test_months: int,
    step_months: int,
    *,
    download: Callable[[str, str, str], pd.DataFrame],
    build_frame: Callable[[pd.DataFrame], pd.DataFrame],
    run_fold: Callable[[pd.DataFrame, list[Fold], str], tuple[RowsT, list[str]]],
) -> tuple[list[TickerRun[RowsT]], dict[str, str]]:
    """Run one study across tickers, recording failures instead of raising.

    ``download`` is passed in rather than imported so each study's tests can
    replace its own module attribute without reaching into this one.
    """
    runs: list[TickerRun[RowsT]] = []
    errors: dict[str, str] = {}

    for requested in tickers:
        try:
            ticker = storage.normalize_ticker(requested)
            raw_df = download(ticker, start, end)
            frame = build_frame(raw_df)
        except (ValueError, FileNotFoundError, OSError) as exc:
            errors[requested] = str(exc)
            continue

        if frame.empty:
            # Feature engineering returns an empty frame for short history on
            # purpose. Say so here: there are no dates to fold, and a traceback
            # from the fold builder would read as a crash rather than a range
            # that is too short.
            errors[requested] = (
                "no usable rows after feature engineering; widen the date range"
            )
            continue

        folds = build_folds(frame["date"], train_months, test_months, step_months)
        rows, skipped = run_fold(frame, folds, ticker)
        runs.append(TickerRun(ticker=ticker, folds=folds, rows=rows, skipped=skipped))

    return runs, errors


def parse_study_args(
    description: str, argv: list[str] | None = None
) -> argparse.Namespace:
    """The CLI shared by both studies; only the description differs."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--tickers", nargs="+", default=list(config.DEFAULT_TICKERS))
    parser.add_argument("--start", default="2015-01-01", help="First date to download")
    parser.add_argument("--end", default=str(date.today()), help="Last date to download")
    parser.add_argument("--train-months", type=int, default=36)
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument("--step-months", type=int, default=6)
    return parser.parse_args(argv)


def base_report(
    *,
    start: str,
    end: str,
    train_months: int,
    test_months: int,
    step_months: int,
    tickers: list[str],
    folds_per_ticker: dict[str, int],
    errors: dict[str, str],
) -> dict[str, Any]:
    """The fields every study report carries, in a stable order."""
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
    }


def format_value(value: float | None) -> str:
    """Three decimal places, or ``n/a`` for a missing measurement."""
    return "n/a" if value is None else f"{value:.3f}"


def format_delta(value: float | None) -> str:
    """A signed four-decimal change, or ``n/a``."""
    return "n/a" if value is None else f"{value:+.4f}"


def format_interval(interval: list[float | None]) -> str:
    """A closed interval with both ends formatted, or ``n/a``."""
    low, high = interval
    return "n/a" if low is None or high is None else f"[{low:.3f}, {high:.3f}]"


def run_cli(
    argv: list[str] | None,
    *,
    description: str,
    run: Callable[[list[str], str, str, int, int, int], dict[str, Any]],
    produced_predictions: Callable[[dict[str, Any]], bool],
    report_path: Callable[[], Path],
    printer: Callable[[dict[str, Any]], None],
) -> int:
    """Parse, run, explain an empty result, and write the report."""
    args = parse_study_args(description, argv)
    try:
        report = run(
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

    if not produced_predictions(report):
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

    return finish_study(report, report_path(), printer)


def finish_study(
    report: dict[str, Any],
    output_path: Path,
    printer: Callable[[dict[str, Any]], None],
) -> int:
    """Write the report, print it, and return the CLI exit code."""
    try:
        storage.atomic_write_json(output_path, report)
    except OSError as exc:
        print(f"error: could not write the report: {exc}", file=sys.stderr)
        return 2

    printer(report)
    print()
    print(f"Report: {output_path}")
    return 0
