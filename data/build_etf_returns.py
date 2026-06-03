from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_PATH = DATA_DIR / "returns.csv"
BACKUP_PATH = DATA_DIR / "returns_stocks_backup.csv"

ETF_TICKERS = (
    "SPY",
    "QQQ",
    "IWM",
    "EFA",
    "EEM",
    "BND",
    "TLT",
    "LQD",
    "HYG",
    "GLD",
    "VNQ",
    "DBC",
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ETF daily simple-return dataset for the portfolio project.")
    parser.add_argument("--start", default="2016-01-01", help="Download start date, inclusive.")
    parser.add_argument("--end", default=None, help="Download end date, exclusive. Defaults to latest available.")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="Output CSV path.")
    parser.add_argument("--no-backup", action="store_true", help="Do not back up an existing returns.csv file.")
    return parser.parse_args()


def extract_close(downloaded: pd.DataFrame) -> pd.DataFrame:
    if isinstance(downloaded.columns, pd.MultiIndex):
        if "Close" in downloaded.columns.get_level_values(0):
            close = downloaded["Close"]
        elif "Adj Close" in downloaded.columns.get_level_values(0):
            close = downloaded["Adj Close"]
        else:
            raise ValueError(f"Could not find Close or Adj Close in downloaded columns: {downloaded.columns}")
    else:
        if "Close" not in downloaded:
            raise ValueError(f"Could not find Close in downloaded columns: {downloaded.columns}")
        close = downloaded[["Close"]]
    close = close.reindex(columns=list(ETF_TICKERS))
    return close.dropna(how="any")


def main() -> None:
    args = parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Downloading ETF adjusted prices: {', '.join(ETF_TICKERS)}")
    downloaded = yf.download(
        tickers=list(ETF_TICKERS),
        start=args.start,
        end=args.end,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    close = extract_close(downloaded)
    if close.empty:
        raise RuntimeError("Downloaded ETF price table is empty.")

    simple_returns = close.pct_change().dropna(how="any")
    if simple_returns.empty:
        raise RuntimeError("Computed ETF return table is empty.")

    output = args.output
    if output.exists() and not args.no_backup and not BACKUP_PATH.exists():
        shutil.copy2(output, BACKUP_PATH)
        log(f"Backed up previous returns file to {BACKUP_PATH}")

    simple_returns.to_csv(output, index_label="Date")
    log(f"Wrote {output}")
    log(f"Rows x assets: {simple_returns.shape[0]:,} x {simple_returns.shape[1]:,}")
    log(f"Date range: {simple_returns.index.min().date()} to {simple_returns.index.max().date()}")


if __name__ == "__main__":
    main()
