import pandas as pd
import yfinance as yf

from . import config, storage


def download_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Download OHLCV stock data from Yahoo Finance and save it as CSV.

    Args:
        ticker: Stock ticker, such as AAPL or MSFT.
        start: Start date in YYYY-MM-DD format.
        end: End date in YYYY-MM-DD format.

    Returns:
        DataFrame with historical stock data.

    Raises:
        ValueError: if the ticker/date arguments are invalid or Yahoo returns nothing.
    """
    ticker = storage.normalize_ticker(ticker)
    start_date, end_date = storage.validate_date_range(start, end)
    start_text, end_text = str(start_date), str(end_date)

    df = yf.download(
        ticker,
        start=start_text,
        end=end_text,
        auto_adjust=False,
        progress=False,
    )

    if df is None or df.empty:
        raise ValueError(
            f"No price data returned for {ticker} between {start_text} and {end_text}. "
            "Check the ticker and the date range."
        )

    # yfinance sometimes returns multi-index columns. Flatten them.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    # yfinance returns the dates as the index, but tolerate a frame that
    # already carries a date column so the reset cannot duplicate it.
    if "date" not in df.columns:
        df.index.name = df.index.name or "Date"
        df = df.reset_index()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]

    output_path = config.raw_path(ticker, start_text, end_text)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    return df
