"""Feature engineering, multicollinearity diagnostics, and feature-set helpers."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create non-leaky domain, lag, moving-average, return-volatility, and calendar features.

    All lag, rolling-level, and return-volatility indicators are strictly shifted
    by at least 1 month so that month *t*'s values never leak into predictors
    constructed before month *t* completes.
    """
    required = {"Date", "Open", "High", "Low", "Close"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame missing columns: {sorted(missing)}")

    out = df.sort_values("Date").reset_index(drop=True).copy()

    # Intra-month OHLC structural features (contemporaneous; known only at month end)
    out["HL_Range"] = out["High"] - out["Low"]
    out["HL_Pct_Range"] = (out["High"] - out["Low"]) / out["Low"].replace(0, np.nan)
    out["Mid_Price"] = (out["High"] + out["Low"]) / 2.0
    out["Open_High_Diff"] = out["High"] - out["Open"]
    out["Open_Low_Diff"] = out["Open"] - out["Low"]
    out["Open_Position"] = np.where(
        out["HL_Range"] > 0,
        (out["Open"] - out["Low"]) / out["HL_Range"],
        0.5,
    )

    # Exploratory target-derived metrics (for EDA visualization & causal lagged return stats)
    out["Monthly_Return_Pct"] = out["Close"].pct_change(fill_method=None) * 100.0
    out["OC_Change"] = out["Close"] - out["Open"]
    out["OC_Return_Pct"] = ((out["Close"] - out["Open"]) / out["Open"]) * 100.0

    # Strictly causal lagged features (shifted >= 1 month)
    out["Prev_Close"] = out["Close"].shift(1)
    out["Prev_Open"] = out["Open"].shift(1)
    out["Prev_High"] = out["High"].shift(1)
    out["Prev_Low"] = out["Low"].shift(1)
    out["Prev_HL_Range"] = out["HL_Range"].shift(1)
    out["Prev_HL_Pct_Range"] = out["HL_Pct_Range"].shift(1)
    out["Prev_Return_Pct"] = out["Monthly_Return_Pct"].shift(1)
    out["Close_Lag2"] = out["Close"].shift(2)
    out["Close_Lag3"] = out["Close"].shift(3)

    # Trailing moving averages, price-level dispersion, and true return volatility
    # All strictly prior months (shifted by 1)
    out["MA_3"] = out["Close"].shift(1).rolling(window=3).mean()
    out["MA_6"] = out["Close"].shift(1).rolling(window=6).mean()
    out["MA_12"] = out["Close"].shift(1).rolling(window=12).mean()
    out["Close_Level_Std_3M"] = out["Close"].shift(1).rolling(window=3).std()
    out["Return_Volatility_3M"] = (
        out["Monthly_Return_Pct"].shift(1).rolling(window=3).std()
    )
    out["Open_Gap"] = out["Open"] - out["Prev_Close"]

    # Calendar & cyclical encoding
    out["Year"] = out["Date"].dt.year
    out["Month_Num"] = out["Date"].dt.month
    out["Quarter"] = out["Date"].dt.quarter
    out["Month_Sin"] = np.sin(2 * np.pi * out["Month_Num"] / 12.0)
    out["Month_Cos"] = np.cos(2 * np.pi * out["Month_Num"] / 12.0)

    # Market regime label for EDA and crisis-regime comparisons
    out["Regime"] = np.where(
        out["Date"] < pd.Timestamp("2018-09-01"),
        "Pre-Crisis (Jul 2005 - Aug 2018)",
        "Post-Crisis (Sep 2018 - Nov 2020)",
    )
    out["Post_Crisis_Flag"] = (out["Date"] >= pd.Timestamp("2018-09-01")).astype(int)

    return out


def compute_vif(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Calculate Variance Inflation Factor (VIF) for a given feature subset."""
    subset = df[feature_cols].dropna().astype(float)
    if subset.empty:
        raise ValueError("No complete rows available for VIF calculation.")

    x_with_const = subset.copy()
    x_with_const.insert(0, "_const_", 1.0)

    records = []
    values = x_with_const.values
    for idx, col in enumerate(x_with_const.columns):
        if col == "_const_":
            continue
        vif_val = float(variance_inflation_factor(values, idx))
        records.append({"Feature": col, "VIF": vif_val})

    return (
        pd.DataFrame(records)
        .sort_values("VIF", ascending=False)
        .reset_index(drop=True)
    )


def get_feature_sets() -> Dict[str, List[str]]:
    """Return curated feature sets distinguishing contemporaneous estimation vs causal forecasting."""
    return {
        "ohlc_base": ["Open", "High", "Low"],
        "ohlc_decollinearized": [
            "Mid_Price",
            "HL_Range",
            "Open_Position",
            "Open_Gap",
            "Return_Volatility_3M",
        ],
        "ohlc_engineered": [
            "Open",
            "High",
            "Low",
            "HL_Range",
            "Open_High_Diff",
            "Open_Low_Diff",
            "Prev_Close",
            "MA_3",
            "Open_Gap",
            "Close_Level_Std_3M",
            "Return_Volatility_3M",
        ],
        "causal_lag_forecast": [
            "Prev_Close",
            "Prev_Open",
            "Prev_High",
            "Prev_Low",
            "Prev_HL_Range",
            "Close_Lag2",
            "Close_Lag3",
            "MA_3",
            "MA_6",
            "MA_12",
            "Close_Level_Std_3M",
            "Return_Volatility_3M",
            "Prev_Return_Pct",
            "Month_Sin",
            "Month_Cos",
        ],
    }
