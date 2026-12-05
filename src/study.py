"""Plumbing shared by the two walk-forward studies.

Both studies download one ticker at a time, build their own frame, roll the same
folds and record a per-ticker failure instead of aborting the run. That loop,
the CLI definition and the report-writing tail live here, so error handling and
exit codes cannot drift between the direction and magnitude commands.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from . import storage
from .validation import DEFAULT_TICKERS, Fold, build_folds


@dataclass(frozen=True)
class TickerRun:
    """One ticker's folds and out-of-sample rows, as returned by a study."""

    ticker: str
    folds: list[Fold]
    rows: Any
    skipped: list[str]


def run_tickers(
    tickers: list[str],
    start: str,
    end: str,
    train_months: int,
    test_months: int,
    step_months: int,
    *,
    download: Callable[[str, str, str], pd.DataFrame],
    build_frame: Callable[[pd.DataFrame], pd.DataFrame],
    run_fold: Callable[[pd.DataFrame, list[Fold], str], tuple[Any, list[str]]],
) -> tuple[list[TickerRun], dict[str, str]]:
    """Run one study across tickers, recording failures instead of raising.

    ``download`` is passed in rather than imported so each study's tests can
    replace its own module attribute without reaching into this one.
    """
    runs: list[TickerRun] = []
    errors: dict[str, str] = {}

    for requested in tickers:
        try:
            ticker = storage.normalize_ticker(requested)
            raw_df = download(ticker, start, end)
            frame = build_frame(raw_df)
        except (ValueError, FileNotFoundError, OSError) as exc:
            errors[requested] = str(exc)
            continue

        folds = build_folds(frame["date"], train_months, test_months, step_months)
        rows, skipped = run_fold(frame, folds, ticker)
        runs.append(
            TickerRun(ticker=ticker, folds=folds, rows=rows, skipped=skipped)
        )

    return runs, errors


def parse_study_args(
    description: str, argv: list[str] | None = None
) -> argparse.Namespace:
    """The CLI shared by both studies; only the description differs."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS))
    parser.add_argument("--start", default="2015-01-01", help="First date to download")
    parser.add_argument("--end", default=str(date.today()), help="Last date to download")
    parser.add_argument("--train-months", type=int, default=36)
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument("--step-months", type=int, default=6)
    return parser.parse_args(argv)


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
