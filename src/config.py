"""Filesystem layout and modeling constants.

Paths are exposed through small functions that read the module-level
directories at call time, so tests (and callers) can redirect the layout
without re-importing the project.  Every helper also refuses to build a path
that escapes its base directory, so a bad ticker cannot write outside the
project even if a caller forgets to validate it first.
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

MODEL_NAMES = ("logistic_regression", "random_forest", "gradient_boosting")
DEFAULT_MODEL = "random_forest"
DEFAULT_TICKERS = ("AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "JPM", "XOM", "JNJ")

# Guards that keep a toy download from being reported as a trained model.
MIN_FEATURE_ROWS = 200
MIN_TEST_ROWS = 30
TRAIN_SIZE = 0.8


def _under(base: Path, *parts: str) -> Path:
    """Join ``parts`` onto ``base`` and reject anything that escapes it."""
    path = base.joinpath(*parts)
    if base.resolve() not in path.resolve().parents:
        raise ValueError(f"Refusing to use a path outside {base}: {path}")
    return path


def ticker_report_dir(ticker: str) -> Path:
    """Directory holding every report artifact for one ticker."""
    return _under(REPORT_DIR, ticker)


def figure_dir(ticker: str) -> Path:
    """Directory holding the plots for one ticker."""
    return ticker_report_dir(ticker) / "figures"


def summary_path(ticker: str) -> Path:
    """Training summary JSON for one ticker."""
    return ticker_report_dir(ticker) / "training_summary.json"


def metrics_path(ticker: str, model_name: str) -> Path:
    """Per-model metrics JSON for one ticker."""
    return ticker_report_dir(ticker) / f"{model_name}_metrics.json"


def model_path(ticker: str, model_name: str) -> Path:
    """Serialised model bundle for one ticker/model pair."""
    return _under(MODEL_DIR, f"{ticker}_{model_name}.joblib")


def processed_path(ticker: str) -> Path:
    """Feature-engineering output for one ticker."""
    return _under(PROCESSED_DATA_DIR, f"{ticker}_features.csv")


def raw_path(ticker: str, start: str, end: str) -> Path:
    """Cached raw download for one ticker and date range."""
    return _under(RAW_DATA_DIR, f"{ticker}_{start}_{end}.csv")


def walkforward_path() -> Path:
    """Pooled walk-forward validation report."""
    return _under(REPORT_DIR, "walkforward.json")


def magnitude_path() -> Path:
    """Pooled next-day magnitude study report."""
    return _under(REPORT_DIR, "magnitude.json")


def ensure_directories() -> None:
    """Create the working directories the pipeline writes into."""
    for path in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, REPORT_DIR):
        path.mkdir(parents=True, exist_ok=True)


ensure_directories()
