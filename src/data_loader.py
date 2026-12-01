"""Data loading and validation utilities for the Yes Bank stock dataset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("Date", "Open", "High", "Low", "Close")


def load_yesbank_data(csv_path: str | Path) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load, parse, validate, and chronologically sort the Yes Bank stock CSV.

    Parameters
    ----------
    csv_path : str | Path
        Path to ``data_YesBank_StockPrices.csv``.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Cleaned chronological DataFrame and a data-quality audit dictionary.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path.resolve()}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to read CSV from {path}: {exc}") from exc

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df = df.copy()
    raw_shape = df.shape

    # Parse 'Jul-05' -> 2005-07-01
    df["Date"] = pd.to_datetime(df["Date"], format="%b-%y", errors="raise")
    for col in ("Open", "High", "Low", "Close"):
        df[col] = pd.to_numeric(df[col], errors="raise")

    # Sort chronologically and reset index
    df = df.sort_values("Date", ascending=True).reset_index(drop=True)

    # Audit checks
    null_counts = df.isnull().sum().to_dict()
    duplicate_rows = int(df.duplicated().sum())
    duplicate_dates = int(df["Date"].duplicated().sum())
    non_positive_prices = int((df[["Open", "High", "Low", "Close"]] <= 0).sum().sum())

    # OHLC consistency: Low <= min(Open, Close) and max(Open, Close) <= High
    ohlc_violations = int(
        (
            (df["Low"] > df[["Open", "Close"]].min(axis=1))
            | (df["High"] < df[["Open", "Close"]].max(axis=1))
        ).sum()
    )

    # Check monthly continuity (expected 1-month steps)
    month_diffs = (
        (df["Date"].dt.year - df["Date"].shift(1).dt.year) * 12
        + (df["Date"].dt.month - df["Date"].shift(1).dt.month)
    ).dropna()
    missing_months = int((month_diffs != 1).sum())

    audit: Dict[str, Any] = {
        "raw_shape": raw_shape,
        "clean_shape": df.shape,
        "date_start": df["Date"].min().strftime("%Y-%m-%d"),
        "date_end": df["Date"].max().strftime("%Y-%m-%d"),
        "null_counts": null_counts,
        "duplicate_rows": duplicate_rows,
        "duplicate_dates": duplicate_dates,
        "non_positive_prices": non_positive_prices,
        "ohlc_violations": ohlc_violations,
        "missing_month_gaps": missing_months,
    }

    logger.info(
        "Loaded Yes Bank dataset: %s rows, %s to %s, OHLC violations=%s",
        df.shape[0],
        audit["date_start"],
        audit["date_end"],
        ohlc_violations,
    )
    return df, audit
