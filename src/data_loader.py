import pandas as pd
import yfinance as yf
from .config import RAW_DATA_DIR


def download_stock_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Download OHLCV stock data from Yahoo Finance and save it as CSV.

    Args:
        ticker: Stock ticker, such as AAPL or MSFT.
        start: Start date in YYYY-MM-DD format.
        end: End date in YYYY-MM-DD format.

    Returns:
        DataFrame with historical stock data.
    """
    ticker = ticker.upper()
    df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for ticker {ticker}. Check the ticker or date range.")

    # yfinance sometimes returns multi-index columns. Flatten them.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    df = df.reset_index()
    df.columns = [str(c).lower().replace(" ", "_") for c in df.columns]

    output_path = RAW_DATA_DIR / f"{ticker}_{start}_{end}.csv"
    df.to_csv(output_path, index=False)

    return df
