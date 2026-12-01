"""Aligned end-to-end experiment & verification runner for Yes Bank ML project."""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

from src.data_loader import load_yesbank_data
from src.features import compute_vif, engineer_features, get_feature_sets
from src.modeling import (
    chronological_split,
    compute_regression_metrics,
    evaluate_model_suite,
    forecast_next_month_close,
    load_model_artifact,
    moving_block_bootstrap_ci,
    save_model_artifact,
    walk_forward_track_c_evaluation,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
warnings.filterwarnings("ignore")


def main() -> None:
    root = Path(__file__).resolve().parent
    df_raw, audit = load_yesbank_data(root / "data" / "data_YesBank_StockPrices.csv")
    df = engineer_features(df_raw)
    fsets = get_feature_sets()

    print("=== DATA AUDIT ===")
    print(json.dumps(audit, indent=2))

    # Hypothesis Tests (Time-Series Aware + Exploratory Non-Parametric)
    h1_df = df[["Prev_Close", "Open"]].dropna()
    r_h1, p_h1 = stats.pearsonr(h1_df["Prev_Close"], h1_df["Open"])
    rho_h1, p_rho_h1 = stats.spearmanr(h1_df["Prev_Close"], h1_df["Open"])

    pre_ret = df.loc[df["Post_Crisis_Flag"] == 0, "Monthly_Return_Pct"].dropna()
    post_ret = df.loc[df["Post_Crisis_Flag"] == 1, "Monthly_Return_Pct"].dropna()
    u_ret, p_h2_ret_mwu = stats.mannwhitneyu(pre_ret, post_ret, alternative="two-sided")

    pre_vol = df.loc[df["Post_Crisis_Flag"] == 0, "HL_Pct_Range"].dropna()
    post_vol = df.loc[df["Post_Crisis_Flag"] == 1, "HL_Pct_Range"].dropna()
    u_vol, p_h2_vol_mwu = stats.mannwhitneyu(pre_vol, post_vol, alternative="two-sided")

    ret_sub = df[["Monthly_Return_Pct", "Post_Crisis_Flag"]].dropna()
    hac_ret = sm.OLS(ret_sub["Monthly_Return_Pct"], sm.add_constant(ret_sub["Post_Crisis_Flag"])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3}
    )
    vol_sub = df[["HL_Pct_Range", "Post_Crisis_Flag"]].dropna()
    hac_logvol = sm.OLS(np.log(vol_sub["HL_Pct_Range"]), sm.add_constant(vol_sub["Post_Crisis_Flag"])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 3}
    )

    adf_close = adfuller(df["Close"].dropna(), result_object=True)
    adf_logret = adfuller(np.log(df["Close"]).diff().dropna(), result_object=True)

    print("\n=== HYPOTHESIS TESTS ===")
    print(f"H1 (Prev_Close vs Open): Pearson r={r_h1:.6f}, p={p_h1:.3e}; Spearman rho={rho_h1:.6f}, p={p_rho_h1:.3e}")
    print(f"H2 (Exploratory Regime Difference - MWU): Return U={u_ret:.1f}, p={p_h2_ret_mwu:.4f}; RelVol U={u_vol:.1f}, p={p_h2_vol_mwu:.3e}")
    print(f"H2 (Time-Series Aware HAC OLS): Return coef={hac_ret.params['Post_Crisis_Flag']:.4f}, p={hac_ret.pvalues['Post_Crisis_Flag']:.4f}; LogVol coef={hac_logvol.params['Post_Crisis_Flag']:.4f}, p={hac_logvol.pvalues['Post_Crisis_Flag']:.3e}")
    print(f"H3 (ADF Stationarity): Close ADF={adf_close.statistic:.4f}, p={adf_close.pvalue:.4f}; LogRet ADF={adf_logret.statistic:.4f}, p={adf_logret.pvalue:.3e}")

    # VIF & Scaler Checks
    print("\n=== VIF: BASE OHLC vs DECOLLINEARIZED ===")
    print(compute_vif(df, fsets["ohlc_base"]).to_string(index=False))
    print(compute_vif(df, fsets["ohlc_decollinearized"]).to_string(index=False))

    X_tr_a, X_te_a, y_tr_a, y_te_a, d_tr_a, d_te_a = chronological_split(df, fsets["ohlc_base"])
    print("\n=== SCALER BENCHMARK (Ridge alpha=0.1, Track A) ===")
    for sname, sc in [("StandardScaler", StandardScaler()), ("MinMaxScaler", MinMaxScaler())]:
        p_sc = Pipeline([("sc", sc), ("m", Ridge(alpha=0.1))]).fit(X_tr_a, y_tr_a)
        print(sname, compute_regression_metrics(y_te_a, p_sc.predict(X_te_a), X_tr_a.shape[1]))

    # Track A: Contemporaneous OHLC Estimation (Sorted strictly by CV_RMSE)
    print("\n=== TRACK A: CONTEMPORANEOUS OHLC ESTIMATION (CV_RMSE-SELECTED) ===")
    res_a, models_a, preds_a = evaluate_model_suite(X_tr_a, X_te_a, y_tr_a, y_te_a)
    print(res_a.to_string(index=False))
    best_a_name = res_a.iloc[0]["Model"]
    ci_a = moving_block_bootstrap_ci(y_te_a, preds_a[best_a_name], block_size=3, n_boot=2000)
    print(f"CV-Selected Track A Champion: {best_a_name} | Block Bootstrap (b=3) 95% CI: {ci_a}")

    # Track B: Contemporaneous Decollinearized Estimation (Sorted strictly by CV_RMSE)
    print("\n=== TRACK B: CONTEMPORANEOUS DECOLLINEARIZED ESTIMATION (CV_RMSE-SELECTED) ===")
    X_tr_b, X_te_b, y_tr_b, y_te_b, _, _ = chronological_split(df, fsets["ohlc_decollinearized"])
    res_b, models_b, preds_b = evaluate_model_suite(X_tr_b, X_te_b, y_tr_b, y_te_b)
    print(res_b.to_string(index=False))

    # Track C: Genuine 1-Month-Ahead Causal Forecasting (Fixed-Train CV Selection + Expanding Walk-Forward)
    print("\n=== TRACK C: GENUINE 1-MONTH-AHEAD CAUSAL FORECASTING (CV_RMSE-SELECTED) ===")
    X_tr_c, X_te_c, y_tr_c, y_te_c, d_tr_c, d_te_c = chronological_split(df, fsets["causal_lag_forecast"])
    res_c, models_c, preds_c = evaluate_model_suite(X_tr_c, X_te_c, y_tr_c, y_te_c, include_return_models=True)
    tscv_c = TimeSeriesSplit(n_splits=5)
    naive_cv_rmse = float(
        np.mean(
            [
                np.sqrt(np.mean((y_tr_c.iloc[val] - X_tr_c["Prev_Close"].iloc[val]) ** 2))
                for _, val in tscv_c.split(X_tr_c)
            ]
        )
    )
    naive_m = compute_regression_metrics(y_te_c, X_te_c["Prev_Close"], 1)

    wf_df, _, _ = walk_forward_track_c_evaluation(df, fsets["causal_lag_forecast"], train_ratio=0.80)

    print(f"Naive Persistence (Close_{{t-1}} -> Close_t): CV_RMSE={naive_cv_rmse:.4f} | Test={naive_m}")
    print(res_c.to_string(index=False))
    print("\n=== TRACK C: EXPANDING WALK-FORWARD (ROLLING-ORIGIN) EVALUATION ===")
    print(wf_df.to_string(index=False))
    best_c_name = res_c.iloc[0]["Model"]
    ci_c = moving_block_bootstrap_ci(y_te_c, preds_c[best_c_name], block_size=3, n_boot=2000)
    print(f"CV-Selected Track C Forecaster: {best_c_name} | Block Bootstrap (b=3) 95% CI: {ci_c}")
    print("NOTE: On held-out forecasting, Naive Persistence & Walk-Forward ARIMA(1,1,1) remain stronger benchmarks than ML models.")

    # Persist deployable artifacts for BOTH tasks clearly separated
    ohlc_path = save_model_artifact(
        models_a[best_a_name],
        root / "models" / "best_yes_bank_loglog_model.joblib",
        metadata={"task_type": "contemporaneous_ohlc_estimation", "model_name": best_a_name, "features": fsets["ohlc_base"], "metrics": res_a.iloc[0].to_dict()},
    )
    ridge_path = save_model_artifact(
        models_a["Ridge_Tuned"],
        root / "models" / "best_yes_bank_ohlc_model.joblib",
        metadata={"task_type": "contemporaneous_ohlc_estimation", "model_name": "Ridge_Tuned", "features": fsets["ohlc_base"], "metrics": res_a.loc[res_a["Model"] == "Ridge_Tuned"].iloc[0].to_dict()},
    )
    forecast_path = save_model_artifact(
        models_c[best_c_name],
        root / "models" / "best_yes_bank_forecast_model.joblib",
        metadata={"task_type": "causal_1m_ahead_forecast", "model_name": best_c_name, "features": fsets["causal_lag_forecast"], "metrics": res_c.iloc[0].to_dict()},
    )

    # Reload sanity checks on held-out test examples
    loaded_est = load_model_artifact(ohlc_path)
    loaded_fc = load_model_artifact(forecast_path)
    fc_nov20 = forecast_next_month_close(loaded_fc, df_raw.iloc[:-1])
    fc_dec20 = forecast_next_month_close(loaded_fc, df_raw)
    print(f"\nSaved Estimation Artifacts -> {ohlc_path.name}, {ridge_path.name}")
    print(f"Saved Forecast Artifact   -> {forecast_path.name}")
    print(f"Track A Held-Out Nov-20 Sanity Pred: {loaded_est['model'].predict(X_te_a.tail(1))[0]:.2f} (Actual: {y_te_a.iloc[-1]:.2f})")
    print(f"Track C Held-Out Nov-20 Forecast   : {fc_nov20} (Actual: {df_raw['Close'].iloc[-1]:.2f})")
    print(f"Track C Next-Month Dec-20 Forecast : {fc_dec20}")


if __name__ == "__main__":
    main()
