"""End-to-end exploratory experiment & verification script for Yes Bank ML project."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller

from src.data_loader import load_yesbank_data
from src.features import compute_vif, engineer_features, get_feature_sets
from src.modeling import (
    chronological_split,
    compute_regression_metrics,
    evaluate_model_suite,
    load_model_artifact,
    save_model_artifact,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def main() -> None:
    root = Path(__file__).resolve().parent
    df_raw, audit = load_yesbank_data(root / "data" / "data_YesBank_StockPrices.csv")
    df = engineer_features(df_raw)

    print("=== DATA AUDIT ===")
    print(json.dumps(audit, indent=2))
    print("\n=== SUMMARY STATS ===")
    print(df[["Open", "High", "Low", "Close", "HL_Range", "Monthly_Return_Pct"]].describe().round(3))

    # Hypothesis Tests
    # H1: Prev_Close (nth month close) vs Open (n+1th month open) correlation
    h1_df = df[["Prev_Close", "Open"]].dropna()
    r_h1, p_h1 = stats.pearsonr(h1_df["Prev_Close"], h1_df["Open"])
    rho_h1, p_rho_h1 = stats.spearmanr(h1_df["Prev_Close"], h1_df["Open"])

    # H2: Pre-Crisis vs Post-Crisis (Sep 2018 Rana Kapoor shock) closing price & monthly return difference
    pre_close = df.loc[df["Post_Crisis_Flag"] == 0, "Close"]
    post_close = df.loc[df["Post_Crisis_Flag"] == 1, "Close"]
    u_stat, p_h2_close = stats.mannwhitneyu(pre_close, post_close, alternative="two-sided")

    pre_ret = df.loc[df["Post_Crisis_Flag"] == 0, "Monthly_Return_Pct"].dropna()
    post_ret = df.loc[df["Post_Crisis_Flag"] == 1, "Monthly_Return_Pct"].dropna()
    u_ret, p_h2_ret_mwu = stats.mannwhitneyu(pre_ret, post_ret, alternative="two-sided")
    t_ret, p_h2_ret = stats.ttest_ind(pre_ret, post_ret, equal_var=False)

    pre_vol = df.loc[df["Post_Crisis_Flag"] == 0, "HL_Pct_Range"].dropna()
    post_vol = df.loc[df["Post_Crisis_Flag"] == 1, "HL_Pct_Range"].dropna()
    u_vol, p_h2_vol = stats.mannwhitneyu(pre_vol, post_vol, alternative="two-sided")

    # H3: Stationarity (ADF test) on Close vs Log-Return
    adf_close = adfuller(df["Close"].dropna(), result_object=True)
    log_ret = np.log(df["Close"]).diff().dropna()
    adf_logret = adfuller(log_ret, result_object=True)

    print("\n=== HYPOTHESIS TESTS ===")
    print(f"H1 (Prev_Close vs Open): Pearson r={r_h1:.6f}, p={p_h1:.3e}; Spearman rho={rho_h1:.6f}, p={p_rho_h1:.3e}")
    print(f"H2a (Close Pre vs Post Sep-2018): Mann-Whitney U={u_stat:.1f}, p={p_h2_close:.3e}, PreMean={pre_close.mean():.2f}, PostMean={post_close.mean():.2f}")
    print(f"H2b (Monthly Return % Pre vs Post Sep-2018): MWU U={u_ret:.1f}, p={p_h2_ret_mwu:.4f}, Welch t={t_ret:.4f}, p={p_h2_ret:.4f}, PreMed={pre_ret.median():.2f}%, PostMed={post_ret.median():.2f}%")
    print(f"H2c (Relative Volatility Pre vs Post Sep-2018): MWU U={u_vol:.1f}, p={p_h2_vol:.3e}, PreMean={pre_vol.mean():.3f}, PostMean={post_vol.mean():.3f}")
    print(f"H3 (ADF Stationarity): Close ADF={adf_close.statistic:.4f}, p={adf_close.pvalue:.4f}; LogRet ADF={adf_logret.statistic:.4f}, p={adf_logret.pvalue:.3e}")

    # VIF Analysis
    fsets = get_feature_sets()
    print("\n=== VIF: BASE OHLC ===")
    print(compute_vif(df, fsets["ohlc_base"]))
    print("\n=== VIF: DECOLLINEARIZED OHLC ===")
    print(compute_vif(df, fsets["ohlc_decollinearized"]))

    # Track A: Base OHLC (Open, High, Low -> Close) Chronological 80/20 Split
    print("\n=== TRACK A: BASE OHLC (Open, High, Low -> Close) ===")
    X_tr_a, X_te_a, y_tr_a, y_te_a, d_tr_a, d_te_a = chronological_split(df, fsets["ohlc_base"])
    print(f"Train: {len(X_tr_a)} rows ({d_tr_a.min().strftime('%b-%y')} to {d_tr_a.max().strftime('%b-%y')})")
    print(f"Test:  {len(X_te_a)} rows ({d_te_a.min().strftime('%b-%y')} to {d_te_a.max().strftime('%b-%y')})")
    res_a, models_a, preds_a = evaluate_model_suite(X_tr_a, X_te_a, y_tr_a, y_te_a)
    print(res_a.to_string(index=False))

    # Track B: Decollinearized OHLC + Causal Lags -> Close
    print("\n=== TRACK B: ENGINEERED DECOLLINEARIZED FEATURES -> Close ===")
    X_tr_b, X_te_b, y_tr_b, y_te_b, d_tr_b, d_te_b = chronological_split(df, fsets["ohlc_decollinearized"])
    print(f"Train: {len(X_tr_b)} rows ({d_tr_b.min().strftime('%b-%y')} to {d_tr_b.max().strftime('%b-%y')})")
    print(f"Test:  {len(X_te_b)} rows ({d_te_b.min().strftime('%b-%y')} to {d_te_b.max().strftime('%b-%y')})")
    res_b, models_b, preds_b = evaluate_model_suite(X_tr_b, X_te_b, y_tr_b, y_te_b)
    print(res_b.to_string(index=False))

    # Track C: Purely Causal 1-Month-Ahead Forecasting (No Current Month Open/High/Low)
    print("\n=== TRACK C: PURELY CAUSAL 1-MONTH-AHEAD FORECASTING ===")
    X_tr_c, X_te_c, y_tr_c, y_te_c, d_tr_c, d_te_c = chronological_split(df, fsets["causal_lag_forecast"])
    print(f"Train: {len(X_tr_c)} rows ({d_tr_c.min().strftime('%b-%y')} to {d_tr_c.max().strftime('%b-%y')})")
    print(f"Test:  {len(X_te_c)} rows ({d_te_c.min().strftime('%b-%y')} to {d_te_c.max().strftime('%b-%y')})")
    res_c, models_c, preds_c = evaluate_model_suite(X_tr_c, X_te_c, y_tr_c, y_te_c)
    # Also compute Naive Persistence baseline (Prev_Close -> Close)
    naive_m = compute_regression_metrics(y_te_c, X_te_c["Prev_Close"], 1)
    print("Naive Persistence (Close_{t-1}):", naive_m)
    print(res_c.to_string(index=False))

    # Save best model from Track A (and Track B)
    best_name_a = res_a.iloc[0]["Model"]
    best_path = save_model_artifact(
        models_a[best_name_a],
        root / "models" / "best_yes_bank_ohlc_model.joblib",
        metadata={"model_name": best_name_a, "features": fsets["ohlc_base"], "metrics": res_a.iloc[0].to_dict()},
    )
    loaded = load_model_artifact(best_path)
    sample_pred = loaded["model"].predict(X_te_a.iloc[:3])
    print(f"\nSaved best model '{best_name_a}' to {best_path}. Sanity check preds: {np.round(sample_pred, 2)}")


if __name__ == "__main__":
    main()
