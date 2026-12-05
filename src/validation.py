"""Folds and interval estimation shared by every out-of-sample study.

The direction and magnitude studies ask different questions, but they must not
disagree about what a test window is or how uncertainty is estimated. Keeping
the window builder and the calendar-block bootstrap here gives both studies one
definition: rolling, non-overlapping test windows with a one-row embargo
applied by each study, and intervals from resampling whole periods rather than
individual days.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

MIN_TRAIN_ROWS = 100
MIN_FOLD_TEST_ROWS = 20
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
    """Rolling windows over the observed dates, oldest first.

    An empty series has no windows and returns an empty list; a caller with no
    rows to fold has a data problem to explain, not a crash to hand the user.
    """
    if train_months <= 0 or test_months <= 0 or step_months <= 0:
        raise ValueError("train_months, test_months and step_months must be positive.")
    if step_months < test_months:
        raise ValueError(
            f"step_months ({step_months}) must be at least test_months ({test_months}); "
            "otherwise test windows overlap and rows are counted twice."
        )

    if len(dates) == 0:
        return []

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


def fold_groups(rows: list[dict[str, Any]]) -> list[np.ndarray]:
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


def cluster_bootstrap(
    rows: list[dict[str, Any]],
    statistic: Callable[[np.ndarray], float | None],
    rounds: int = BOOTSTRAP_ROUNDS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float | None, float | None]:
    """Percentile interval from resampling whole calendar blocks.

    Daily rows inside a block are serially dependent, and simultaneous blocks in
    different tickers move with the same market, so resampling individual rows
    would pretend there is more independent evidence than there is. With fewer
    than two blocks (no labels at all, or a single test window) the sample falls
    back to resampling rows, which understates the uncertainty; read such an
    interval as indicative only.

    A study with 18 calendar blocks has too few for an exact interval, so this
    percentile interval is approximate; it is used to judge the point estimate,
    not to pin a precise bound.
    """
    groups = fold_groups(rows)
    generator = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(rounds):
        if len(groups) >= 2:
            chosen = generator.integers(0, len(groups), len(groups))
            sample = np.concatenate([groups[position] for position in chosen])
        else:
            sample = generator.integers(0, len(rows), len(rows))
        value = statistic(sample)
        if value is not None:
            values.append(value)
    if not values:
        return None, None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
