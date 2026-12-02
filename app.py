"""Interactive Streamlit predictor for Yes Bank Closing Price (Research Prototype)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import load_yesbank_data
from src.features import engineer_features, get_feature_sets
from src.modeling import (
    build_next_month_feature_row,
    chronological_split,
    compute_regression_metrics,
    forecast_next_month_close,
    load_model_artifact,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "data_YesBank_StockPrices.csv"
FIG_DIR = ROOT / "outputs" / "figures"
TRACK_C_MODEL_PATH = ROOT / "models" / "best_yes_bank_forecast_model.joblib"
TRACK_A_LOGLOG_PATH = ROOT / "models" / "best_yes_bank_loglog_model.joblib"
TRACK_A_RIDGE_PATH = ROOT / "models" / "best_yes_bank_ohlc_model.joblib"

# Verified benchmark figures matching outputs/reproducibility_log.txt
FIXED_BENCHMARK_ROWS = [
    ("Return_XGBoost_Tuned [CV Winner]", "Selected (#1 CV)", 11.8713, 25.4121, 41.3462, 0.8927, 24.03),
    ("Return_Lasso_Tuned", "Non-selected", 11.9509, 25.1800, 40.7972, 0.8956, 24.23),
    ("Naive_Persistence (Close_{t-1})", "Baseline Benchmark", 12.0352, 24.2406, 39.3476, 0.9028, 23.03),
    ("Lasso_Tuned (Level Target)", "Non-selected", 12.4497, 35.2942, 51.6864, 0.8324, 40.84),
    ("ElasticNet_Tuned (Level Target)", "Non-selected", 12.7346, 38.5973, 57.2248, 0.7945, 45.73),
    ("Ridge_Tuned (Level Target)", "Non-selected", 12.8857, 38.0796, 56.5468, 0.7994, 45.17),
    ("XGBoost_Tuned (Level Target)", "Non-selected", 48.1652, 30.8995, 40.0137, 0.8995, 41.79),
    ("XGBoost_Baseline (Level Target)", "Non-selected (Worst CV)", 54.5351, 23.3980, 37.9548, 0.9096, 26.26),
]

WALK_FORWARD_ROWS = [
    ("WF_ARIMA(1,1,1)", 24.5671, 39.1190, 0.9040, 22.24),
    ("WF_Level_XGBoost(200,d=4,lr=0.05)", 25.7528, 39.1653, 0.9037, 28.23),
    ("Naive_Persistence (Close_{t-1})", 24.2406, 39.3476, 0.9028, 23.03),
    ("WF_Return_Ridge(alpha=10)", 25.9108, 40.5509, 0.8968, 23.98),
    ("WF_Return_XGBoost(50,d=2,lr=0.01)", 25.0991, 40.7635, 0.8957, 23.53),
    ("WF_Return_Lasso(alpha=0.01)", 25.9234, 40.8571, 0.8953, 23.94),
]


@st.cache_resource
def load_resources() -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Load validated historical data, engineered table, and saved joblib model bundles."""
    df_raw, audit = load_yesbank_data(DATA_PATH, strict=True)
    forecast_bundle = load_model_artifact(TRACK_C_MODEL_PATH)
    loglog_bundle = load_model_artifact(TRACK_A_LOGLOG_PATH)
    ridge_bundle = load_model_artifact(TRACK_A_RIDGE_PATH)
    return df_raw, audit, forecast_bundle, loglog_bundle, ridge_bundle


def render_executive_kpis() -> None:
    """Display top-level Naive Persistence vs. ML benchmark cards."""
    st.markdown("### Baseline-First Benchmark Summary (Held-Out Test: Jan 2018 – Nov 2020)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Naive Persistence (Baseline)",
        "INR 39.35 RMSE",
        delta="MAE 24.24 | MAPE 23.03%",
        delta_color="off",
    )
    c2.metric(
        "WF_ARIMA(1,1,1) (Walk-Forward)",
        "INR 39.12 RMSE",
        delta="-0.23 vs Naive | MAPE 22.24%",
        delta_color="normal",
    )
    c3.metric(
        "Return_XGBoost_Tuned (Track C CV #1)",
        "INR 41.35 RMSE",
        delta="+2.00 RMSE vs Naive (Trails)",
        delta_color="inverse",
    )
    c4.metric(
        "Track A Estimation (Not Forecast)",
        "INR 15.86 RMSE",
        delta="R2 0.9847 | Needs Month High/Low",
        delta_color="off",
    )


def render_history_and_forecast_chart(
    history_slice: pd.DataFrame,
    forecast_out: Dict[str, Any],
    actual_next: float | None = None,
) -> plt.Figure:
    """Plot recent closing trajectory plus 1-month-ahead Track C vs Naive forecast."""
    tail = history_slice.tail(24).copy()
    next_date = tail["Date"].iloc[-1] + pd.DateOffset(months=1)

    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.plot(tail["Date"], tail["Close"], color="#0b2d5c", lw=2.2, marker="o", ms=4, label="Historical Close")
    ax.scatter(
        [next_date],
        [forecast_out["last_known_close"]],
        color="#d95f02",
        s=90,
        marker="s",
        zorder=5,
        label=f"Naive Persistence: INR {forecast_out['last_known_close']:.2f}",
    )
    ax.scatter(
        [next_date],
        [forecast_out["predicted_close"]],
        color="#1b9e77",
        s=110,
        marker="^",
        zorder=6,
        label=f"Track C Return_XGBoost_Tuned: INR {forecast_out['predicted_close']:.2f}",
    )
    if actual_next is not None:
        ax.scatter(
            [next_date],
            [actual_next],
            color="#111111",
            s=95,
            marker="*",
            zorder=7,
            label=f"Actual Realized Close: INR {actual_next:.2f}",
        )

    ax.set_title(f"Trailing 24 Months + 1-Month-Ahead Causal Forecast ({forecast_out['forecast_month']})")
    ax.set_xlabel("Month")
    ax.set_ylabel("Closing Price (INR)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    return fig


def render_track_c_tab(df_raw: pd.DataFrame, forecast_bundle: Dict[str, Any]) -> None:
    """Render genuine 1-month-ahead causal forecast interface with Naive comparison."""
    st.subheader("Track C: Genuine 1-Month-Ahead Causal Forecasting")
    st.info(
        "Uses only strictly prior t-1..t-12 history (`forecast_next_month_close()`). "
        "Note: On the 35-month held-out test set, Naive Persistence (`INR 39.35`) outperformed the CV-selected ML model (`INR 41.35`)."
    )

    source_mode = st.radio(
        "Input History Source",
        ["Select Cutoff from Yes Bank Dataset (Jul-2005 – Nov-2020)", "Upload Validated Monthly OHLC CSV"],
        horizontal=True,
    )

    active_history = df_raw
    actual_next: float | None = None

    if source_mode == "Select Cutoff from Yes Bank Dataset (Jul-2005 – Nov-2020)":
        month_labels = df_raw["Date"].dt.strftime("%b-%Y").tolist()
        valid_indices = list(range(148, len(df_raw)))  # Minimum post-Nov-2017 cutoff
        selected_idx = st.selectbox(
            "Forecast using OHLC data available through end of month:",
            options=valid_indices,
            index=len(valid_indices) - 1,
            format_func=lambda idx: f"{month_labels[idx]} (Last Close: INR {df_raw.loc[idx, 'Close']:.2f})",
        )
        active_history = df_raw.iloc[: selected_idx + 1].copy()
        if selected_idx + 1 < len(df_raw):
            actual_next = float(df_raw.loc[selected_idx + 1, "Close"])
    else:
        st.caption(
            "Supported CSV schema: columns `Date, Open, High, Low, Close` (>= 13 continuous monthly rows). "
            "Supported `Date` formats: `Jul-05` (`%b-%y`), `Jul-2005` (`%b-%Y`), `2005-07-01` (`%Y-%m-%d`), "
            "`2005-07` (`%Y-%m`), or `2005/07/01` (`%Y/%m/%d`). Validated strictly in memory per session."
        )
        uploaded = st.file_uploader(
            "Upload monthly OHLC CSV (in-memory validation; >= 13 rows)",
            type=["csv"],
            help="Supports Jul-05 (%b-%y), Jul-2005 (%b-%Y), and standard ISO dates (2005-07-01, 2005-07, 2005/07/01).",
        )
        if uploaded is not None:
            try:
                active_history, _ = load_yesbank_data(io.BytesIO(uploaded.getvalue()), strict=True)
                st.success(f"Validated {len(active_history)} continuous monthly OHLC rows in memory.")
            except ValueError as exc:
                st.error(f"Fail-fast validation rejected CSV: {exc}")
                return

    try:
        forecast_out = forecast_next_month_close(forecast_bundle, active_history)
    except ValueError as exc:
        st.error(f"Unable to compute 1-month-ahead forecast: {exc}")
        return
    naive_pred = forecast_out["last_known_close"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Target Month", forecast_out["forecast_month"])
    m2.metric("Track C ML Forecast", f"INR {forecast_out['predicted_close']:.2f}", f"{forecast_out['implied_return_pct']:+.2f}% vs t-1")
    m3.metric("Naive Persistence Baseline", f"INR {naive_pred:.2f}", "0.00% change baseline", delta_color="off")
    if actual_next is not None:
        ml_err = forecast_out["predicted_close"] - actual_next
        m4.metric("Actual Realized Close", f"INR {actual_next:.2f}", f"ML Err: {ml_err:+.2f}")
    else:
        m4.metric("Horizon Status", "Out-of-Sample", "Beyond Nov-2020 dataset", delta_color="off")

    fig = render_history_and_forecast_chart(active_history, forecast_out, actual_next=actual_next)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    with st.expander("Inspect Causal Feature Vector (Shared Pipeline)"):
        x_next, next_dt = build_next_month_feature_row(active_history)
        x_next_display = x_next[forecast_out["features_used"]].copy()
        x_next_display.insert(0, "Target_Month", next_dt.strftime("%Y-%m-%d"))
        st.caption(f"Exact 1-month-ahead inference feature row built for **{forecast_out['forecast_month']}**:")
        st.dataframe(x_next_display, width="stretch", hide_index=True)

        df_feat = engineer_features(active_history)
        hist_display = df_feat[["Date", *forecast_out["features_used"]]].tail(4).copy()
        hist_display["Date"] = hist_display["Date"].dt.strftime("%Y-%m-%d")
        st.caption("Trailing historical rows (all causal features lagged >= 1 month):")
        st.dataframe(hist_display, width="stretch", hide_index=True)


def render_track_a_tab(
    df_raw: pd.DataFrame,
    loglog_bundle: Dict[str, Any],
    ridge_bundle: Dict[str, Any],
) -> None:
    """Render contemporaneous intra-month OHLC estimator with strict caveats."""
    st.subheader("Track A: Contemporaneous Intra-Month Fair-Value Estimator")
    st.warning(
        "Estimation Only — NOT Future Forecasting: Track A requires the target month's realized `Open_t`, `High_t`, "
        "and `Low_t` bounds, which are only completely known at month-end."
    )

    df_feat = engineer_features(df_raw)
    fsets = get_feature_sets()
    _, X_te_a, _, y_te_a, _, d_te_a = chronological_split(df_feat, fsets["ohlc_base"])
    sample_months = d_te_a.dt.strftime("%b-%Y").tolist()
    preset_choice = st.selectbox(
        "Load Held-Out Test Month Preset (or enter custom OHLC below):",
        options=list(range(len(sample_months))),
        index=len(sample_months) - 1,
        format_func=lambda i: f"{sample_months[i]} (Actual Close: INR {y_te_a.iloc[i]:.2f})",
    )
    row = X_te_a.iloc[preset_choice]
    actual_close = float(y_te_a.iloc[preset_choice])

    col1, col2, col3 = st.columns(3)
    in_open = col1.number_input("Open_t (INR)", min_value=0.01, value=float(row["Open"]), step=1.0)
    in_high = col2.number_input("High_t (INR)", min_value=0.01, value=float(row["High"]), step=1.0)
    in_low = col3.number_input("Low_t (INR)", min_value=0.01, value=float(row["Low"]), step=1.0)

    if in_low > in_high or not (in_low <= in_open <= in_high):
        st.error("OHLC consistency check failed: require Low_t <= Open_t <= High_t.")
        return

    X_input = pd.DataFrame([{"Open": in_open, "High": in_high, "Low": in_low}])
    est_loglog = float(loglog_bundle["model"].predict(X_input)[0])
    est_ridge = float(ridge_bundle["model"].predict(X_input)[0])

    r1, r2, r3 = st.columns(3)
    r1.metric("Ridge_LogLog_Tuned (CV #1)", f"INR {est_loglog:.2f}", "Held-out MAPE 8.42%")
    r2.metric("Ridge_Tuned (Raw-Scale)", f"INR {est_ridge:.2f}", "Held-out R2 0.9848")
    r3.metric("Preset Actual Close", f"INR {actual_close:.2f}", "Reference for unchanged preset", delta_color="off")

    te_preds = loglog_bundle["model"].predict(X_te_a)
    te_metrics = compute_regression_metrics(y_te_a, te_preds, n_features=3)
    st.caption(
        f"Verified Track A Held-Out Metrics across 37 test months: RMSE INR {te_metrics['RMSE']:.2f}, "
        f"MAE INR {te_metrics['MAE']:.2f}, R2 {te_metrics['R2']:.4f}, MAPE {te_metrics['MAPE_Pct']:.2f}%."
    )


def render_benchmarks_tab() -> None:
    """Display full Track C fixed-train, walk-forward, and hypothesis tables & charts."""
    st.subheader("Naive Persistence vs. ML & Walk-Forward Benchmarks")
    hero_path = FIG_DIR / "25_naive_baseline_vs_ml_hero.png"
    wf_path = FIG_DIR / "19_model3_boosting_trackA_vs_trackC.png"
    if hero_path.exists():
        st.image(str(hero_path), caption="Lead Benchmark Comparison: Naive Persistence vs. ML & ARIMA", width="stretch")
    if wf_path.exists():
        st.image(str(wf_path), caption="Track A Boosting vs. Track C Expanding Walk-Forward RMSE", width="stretch")

    st.markdown("#### 1. Fixed-Train CV Selection vs. Naive Persistence *(Including Non-Selected Baselines)*")
    fixed_df = pd.DataFrame(
        FIXED_BENCHMARK_ROWS,
        columns=["Model", "Selection_Status", "CV_RMSE", "Test_MAE", "Test_RMSE", "Test_R2", "Test_MAPE_Pct"],
    )
    st.dataframe(fixed_df, width="stretch", hide_index=True)

    st.markdown("#### 2. Expanding Walk-Forward (Rolling-Origin) Comparison *(35 Test Months)*")
    wf_table = pd.DataFrame(
        WALK_FORWARD_ROWS,
        columns=["Model", "WF_MAE", "WF_RMSE", "WF_R2", "WF_MAPE_Pct"],
    )
    st.dataframe(wf_table, width="stretch", hide_index=True)


def render_explainability_tab() -> None:
    """Display SHAP, permutation importance, and VIF multicollinearity artifacts."""
    st.subheader("Model Explainability & Feature Diagnostics")
    c1, c2 = st.columns(2)
    shap_bar = FIG_DIR / "23_explainability_coef_and_shap.png"
    shap_swarm = FIG_DIR / "24_shap_summary_beeswarm.png"
    vif_fig = FIG_DIR / "16_vif_multicollinearity.png"
    if shap_bar.exists():
        c1.image(str(shap_bar), caption="Standardized Coefficients & Mean |SHAP| Impact", width="stretch")
    if shap_swarm.exists():
        c2.image(str(shap_swarm), caption="SHAP Summary Beeswarm Plot (Track A)", width="stretch")
    if vif_fig.exists():
        st.image(str(vif_fig), caption="Multicollinearity Reduction: Raw OHLC (Max VIF 81.93) vs. Decollinearized (Max VIF 1.79)", width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Yes Bank Stock Price Predictor | ML Research Prototype",
        page_icon="📈",
        layout="wide",
    )
    st.title("Yes Bank Monthly Closing Price Predictor")
    st.caption(
        "Research & Evaluation Prototype | 185 Monthly NSE OHLC Records (Jul-2005 – Nov-2020) | "
        "Track C 1-Month-Ahead Forecasting vs. Naive Persistence & Track A Intra-Month Estimation"
    )

    df_raw, audit, forecast_bundle, loglog_bundle, ridge_bundle = load_resources()

    with st.sidebar:
        st.header("Pipeline Status")
        st.write(f"**Dataset:** {audit['clean_shape'][0]} months ({audit['date_start']} to {audit['date_end']})")
        st.write(f"**Data Integrity:** 0 nulls, 0 duplicates, 0 OHLC violations, 0 gaps")
        st.write(f"**Track C Artifact:** `{forecast_bundle['metadata'].get('model_name', 'Return_XGBoost_Tuned')}`")
        st.write(f"**Track A Artifact:** `{loglog_bundle['metadata'].get('model_name', 'Ridge_LogLog_Tuned')}`")
        st.divider()
        st.markdown(
            "**Prototype Notice:** Educational & technical portfolio evaluation tool only. "
            "Do not use for live financial or trading decisions."
        )

    render_executive_kpis()
    tab1, tab2, tab3, tab4 = st.tabs([
        "Track C: 1-Month-Ahead Forecast",
        "Track A: Intra-Month Estimator",
        "Baseline & Walk-Forward Benchmarks",
        "Explainability (SHAP & VIF)",
    ])
    with tab1:
        render_track_c_tab(df_raw, forecast_bundle)
    with tab2:
        render_track_a_tab(df_raw, loglog_bundle, ridge_bundle)
    with tab3:
        render_benchmarks_tab()
    with tab4:
        render_explainability_tab()


if __name__ == "__main__":
    main()
