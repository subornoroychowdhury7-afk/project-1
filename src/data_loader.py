"""Fail-fast data loading and integrity validation for the Yes Bank stock dataset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import IO, Any, Dict, Tuple, Union

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("Date", "Open", "High", "Low", "Close")
SUPPORTED_DATE_FORMATS = (
    "%b-%y",
    "%b-%Y",
    "%Y-%m-%d",
    "%Y-%m",
    "%Y/%m/%d",
    "%Y-%m-%d %H:%M:%S",
)


def _parse_monthly_dates(date_series: pd.Series) -> pd.Series:
    """Strictly parse supported monthly date strings without ambiguous locale guessing."""
    raw = date_series.astype(str).str.strip()
    empty_mask = date_series.isna() | raw.isin({"", "nan", "NaT", "None"})
    if empty_mask.any():
        raise ValueError("Missing or empty Date values encountered.")

    parsed = pd.Series(pd.NaT, index=date_series.index, dtype="datetime64[ns]")
    for fmt in SUPPORTED_DATE_FORMATS:
        unresolved = parsed.isna()
        if not unresolved.any():
            break
        candidate = pd.to_datetime(raw[unresolved], format=fmt, errors="coerce")
        parsed.loc[unresolved] = candidate

    if parsed.isna().any():
        bad_vals = raw[parsed.isna()].unique().tolist()[:5]
        raise ValueError(
            f"Unsupported or invalid Date values {bad_vals}. "
            "Supported formats: 'Jul-05' (%b-%y), 'Jul-2005' (%b-%Y), "
            "'2005-07-01' (%Y-%m-%d), '2005-07' (%Y-%m), or '2005/07/01' (%Y/%m/%d)."
        )
    return parsed


def load_yesbank_data(
    csv_path: Union[str, Path, IO[bytes], IO[str]], strict: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load, parse, validate, and chronologically sort a monthly Yes Bank OHLC CSV.

    Parameters
    ----------
    csv_path : str | Path | IO[bytes] | IO[str]
        File path or in-memory stream containing ``Date, Open, High, Low, Close``
        columns. Accepts ``Jul-05`` (``%b-%y``), ``Jul-2005`` (``%b-%Y``), and
        standard ISO dates (``%Y-%m-%d``, ``%Y-%m``, ``%Y/%m/%d``).
    strict : bool, default=True
        When True, immediately raise ``ValueError`` if any integrity check fails
        (null values, duplicate rows/dates, non-positive prices, OHLC boundary
        violations, or missing monthly intervals).

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Cleaned chronological DataFrame and a data-quality audit dictionary.
    """
    is_path_like = isinstance(csv_path, (str, Path))
    source_label: str
    if is_path_like:
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found at: {path.resolve()}")
        source_label = str(path)
        csv_input: Any = path
    else:
        source_label = "<in-memory CSV stream>"
        if hasattr(csv_path, "seek"):
            csv_path.seek(0)
        csv_input = csv_path

    try:
        df = pd.read_csv(csv_input)
    except Exception as exc:
        raise RuntimeError(f"Failed to read CSV from {source_label}: {exc}") from exc

    if df.empty or len(df) < 2:
        raise ValueError(f"Dataset from {source_label} has insufficient rows: {len(df)}.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df = df.copy()
    raw_shape = df.shape

    # Detect nulls before parsing so missing fields are reported clearly
    pre_nulls = {col: int(df[col].isnull().sum()) for col in REQUIRED_COLUMNS}
    if strict and any(v > 0 for v in pre_nulls.values()):
        raise ValueError(f"Data audit failed — missing/null values detected: {pre_nulls}")

    # Strictly parse supplied ('Jul-05') or standard ISO ('2005-07-01') monthly dates
    try:
        df["Date"] = _parse_monthly_dates(df["Date"])
        for col in ("Open", "High", "Low", "Close"):
            df[col] = pd.to_numeric(df[col], errors="raise")
    except Exception as exc:
        raise ValueError(f"Data audit failed during type parsing: {exc}") from exc

    # Sort chronologically and reset index
    df = df.sort_values("Date", ascending=True).reset_index(drop=True)

    # Integrity audit checks
    null_counts = {col: int(df[col].isnull().sum()) for col in REQUIRED_COLUMNS}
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

    # Check monthly continuity (expected 1-month steps between consecutive records)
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

    if strict:
        failures = []
        if any(v > 0 for v in null_counts.values()):
            failures.append(f"null_counts={null_counts}")
        if duplicate_rows > 0:
            failures.append(f"duplicate_rows={duplicate_rows}")
        if duplicate_dates > 0:
            failures.append(f"duplicate_dates={duplicate_dates}")
        if non_positive_prices > 0:
            failures.append(f"non_positive_prices={non_positive_prices}")
        if ohlc_violations > 0:
            failures.append(f"ohlc_violations={ohlc_violations}")
        if missing_months > 0:
            failures.append(f"missing_month_gaps={missing_months}")
        if failures:
            raise ValueError(
                "Data audit failed in strict mode: " + "; ".join(failures)
            )

    logger.info(
        "Loaded & validated Yes Bank dataset: %s rows, %s to %s (all strict checks passed)",
        df.shape[0],
        audit["date_start"],
        audit["date_end"],
    )
    return df, audit
