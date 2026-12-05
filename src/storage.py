"""Ticker/date validation and crash-safe artifact writes.

Every path that embeds user input goes through :func:`normalize_ticker` and
:func:`validate_date_range`, and every artifact is written atomically so a
concurrent reader never sees a half-written model or report.
"""

import io
import json
import os
import re
import tempfile
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import joblib

# Letters, digits and the punctuation real Yahoo Finance symbols use
# (BRK-B, ^GSPC, EURUSD=X, BTC-USD).  This also blocks path separators.
TICKER_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.\-^=]{0,14}$")

# A Windows reader keeps the destination open for the duration of its read;
# retry long enough to outlast a burst of concurrent loads (about one second).
_REPLACE_ATTEMPTS = 20
_REPLACE_DELAY_SECONDS = 0.05


def normalize_ticker(value: str) -> str:
    """Return an upper-case ticker or raise ``ValueError`` with a usable message."""
    ticker = (value or "").strip().upper()
    if not ticker:
        raise ValueError("A ticker symbol is required (for example AAPL).")
    if not TICKER_PATTERN.fullmatch(ticker):
        raise ValueError(
            f"Invalid ticker {value!r}: use 1-15 characters from A-Z, 0-9 and . - ^ = "
            "(for example AAPL, BRK-B, ^GSPC)."
        )
    return ticker


def parse_date(value: Any, label: str) -> date:
    """Parse an ISO ``YYYY-MM-DD`` date or raise ``ValueError`` naming the field."""
    try:
        return date.fromisoformat(str(value))
    except (TypeError, ValueError):
        raise ValueError(f"Invalid {label} date {value!r}: use YYYY-MM-DD.") from None


def validate_date_range(start: Any, end: Any) -> tuple[date, date]:
    """Validate a start/end pair and return the parsed dates."""
    start_date = parse_date(start, "start")
    end_date = parse_date(end, "end")
    if start_date >= end_date:
        raise ValueError(f"Start date {start_date} must be before end date {end_date}.")
    return start_date, end_date


def _retry(action: Callable[[], Any]) -> Any:
    """Run ``action``, retrying the brief lock Windows takes during a replace."""
    for _ in range(_REPLACE_ATTEMPTS - 1):
        try:
            return action()
        except PermissionError:
            time.sleep(_REPLACE_DELAY_SECONDS)
    return action()


def _replace(source: Path, destination: Path) -> None:
    # Windows refuses to replace a file another process is still reading, so
    # retrying keeps a concurrent predict/report read from failing the write.
    _retry(lambda: os.replace(source, destination))


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle_fd, temp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle_fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Serialise ``payload`` to strict JSON (no NaN/Infinity) and move it into place."""
    text = json.dumps(payload, indent=2, allow_nan=False)
    _write_atomic(path, text.encode("utf-8"))


def atomic_joblib_dump(payload: Any, path: Path) -> None:
    """Pickle ``payload`` with joblib into memory, then swap the file atomically."""
    buffer = io.BytesIO()
    joblib.dump(payload, buffer)
    _write_atomic(path, buffer.getvalue())


def load_joblib(path: Path) -> Any:
    """Load a joblib bundle, retrying the brief Windows lock left by a replace."""
    return _retry(lambda: joblib.load(path))
