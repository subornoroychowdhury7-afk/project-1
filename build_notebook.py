"""Programmatically construct Yes_Bank_Stock_Closing_Price_Prediction.ipynb."""

from pathlib import Path
import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python"}

    cells = []

    # ------------------------------------------------------------------
    # TITLE & PROJECT OVERVIEW
    # ------------------------------------------------------------------
    cells.append(md("""
# **Project Name** - Regression: Yes Bank Stock Closing Price Prediction
"""))

    cells.append(md("""
##### **Project Type** - EDA & Supervised Regression / Time-Series Forecasting
##### **Contribution** - Individual
##### **Domain** - Banking & Financial Markets (NSE: YESBANK)
##### **Tech Stack** - Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-Learn, SciPy, Statsmodels, XGBoost, SHAP, Joblib
"""))

    cells.append(md("""
# **Project Summary -**

Yes Bank Limited, once one of India's fastest-growing private sector banks, experienced an extraordinary rise from its IPO era in **July 2005** (closing at **INR 12.46**) to an all-time monthly high of **INR 404.00** (monthly close peak **INR 367.90** in July 2018), followed by a catastrophic collapse triggered in **September 2018** when the Reserve Bank of India (RBI) declined to extend co-founder Rana Kapoor's tenure amid governance and NPA under-reporting disclosures. By **July 2020**, following the March 2020 RBI moratorium and reconstruction scheme, the monthly closing price fell to **INR 11.95**.

This project builds an **end-to-end research pipeline** on **185 continuous monthly records (`Jul-2005` to `Nov-2020`)** to predict Yes Bank's monthly closing stock price (`Close`) and evaluate how linear, regularized, target-conditioned, and tree-based ensemble models perform across structural market regimes.

Following the project architecture, the workflow progresses through six disciplined stages:
1. **Exploratory Data Analysis (UBM Rule - Univariate, Bivariate, Multivariate):** Twenty visualizations covering monthly candlestick structure, 3M/6M/12M moving averages, underwater drawdowns, ACF/PACF correlograms, return distributions, crisis regime shifts, `Close(n)` vs `Open(n+1)` continuity, correlation heatmaps, pair plots, and Variance Inflation Factor (VIF) multicollinearity diagnostics.
2. **Data Clean-up & Integrity Audit:** Programmatic verification confirming **0 missing values**, **0 duplicate rows/dates**, **0 non-positive prices**, **0 OHLC boundary violations**, and **0 missing monthly intervals**, while documenting minor data-dictionary typos in the reference brief.
3. **Time-Series-Aware Hypothesis Testing:** (H1) descriptive price-level continuity (`r = 0.99995, rho = 0.99981` without i.i.d. level p-values) paired with stationary opening-gap (`std = 1.24%`, ADF $p = 1.49 \times 10^{-18}$) and stationary return-continuity HAC/block-bootstrap tests (`r = 0.9953`, 95% CI `[0.9923, 0.9971]`, block-perm $p = 0.0005$); (H2) Newey-West HAC autocorrelation-robust tests (`p = 0.0118` returns; `p = 7.97e-8` log relative volatility) plus exploratory Mann-Whitney U checks showing post-Sep 2018 regime shifts; and (H3) raw `Close` non-stationarity (ADF $p = 0.3291$) resolved by log-differencing (ADF $p = 1.29 \times 10^{-21}$).
4. **Feature Engineering & Pre-processing:** Strictly causal lag/rolling indicators (`Prev_Close`, `MA_3`, `MA_6`, `MA_12`, `Close_Level_Std_3M`, `Return_Volatility_3M`), decollinearized OHLC transforms reducing max VIF from **81.93** to **1.79**, chronological **80/20 splitting** (`Jul-05 to Oct-17` train vs `Nov-17 to Nov-20` test), and leakage-free `StandardScaler` + `log1p` target conditioning.
5. **CV-Selected Multi-Track Modeling:** Strict **`TimeSeriesSplit(5)` `CV_RMSE`** model selection inside `X_train` (zero test peeking!) explicitly separating **Track A/B Contemporaneous Estimation** (`Open_t, High_t, Low_t -> Close_t`) from **Track C Genuine 1-Month-Ahead Causal Forecasting** (`t-1..t-12 -> Close_t` before month $t$ begins).
6. **Explainability, Block Bootstrap, Interactive App & Reproducible Inference:** SHAP and standardized-coefficient interpretability, **Moving Block Bootstrap (`b=3`) 95% CIs**, pinned cross-platform dependencies in `requirements.txt` (`xgboost==3.4.1`, `streamlit==1.68.0`, `shap==0.54.1`), an interactive **Streamlit predictor (`app.py`)**, and `joblib` persistence for **both** Track A estimation and Track C forecasting (`forecast_next_month_close`).

**Headline Results & Honest Benchmarking:** Selected strictly by `TimeSeriesSplit` `CV_RMSE`, **`Ridge_LogLog_Tuned`** (`CV_RMSE = 5.23`) wins Track A *contemporaneous intra-month estimation* (`Test RMSE = INR 15.86`, `MAE = INR 9.59`, $R^2 = 0.9847$, `MAPE = 8.42%`; Block Bootstrap 95% CI: `[5.54%, 12.11%]`). **Critically, Track A uses same-month `[High_t, Low_t]` and CANNOT predict next month ahead-of-time.** On **Track C genuine 1-month-ahead forecasting**, CV-selected **`Return_XGBoost_Tuned`** (`CV_RMSE = 11.87`, held-out `Test RMSE = INR 41.35`, `MAE = INR 25.41`, `MAPE = 24.03%`) **did not beat Naïve Persistence (`RMSE = INR 39.35`, `MAE = INR 24.24`, `MAPE = 23.03%`) on the fixed test set**. While non-selected `XGBoost_Baseline` scored lower test `RMSE` (`INR 37.95`) and `MAE` (`INR 23.40`), its training `CV_RMSE` was much worse (`54.54`) and its test `MAPE` was worse (`26.26%`). In expanding walk-forward evaluation (`WF_ARIMA(1,1,1)` `RMSE = INR 39.12`, `MAPE = 22.24%`; `WF_Level_XGBoost` `RMSE = INR 39.17`, `MAE = INR 25.75`, `MAPE = 28.23%`), **no single model wins every metric and no ML approach shows a consistent advantage over persistence** across this **research prototype** (dataset: `data_YesBank_StockPrices.csv`, Jul 2005–Nov 2020).
"""))

    cells.append(md("""
# **GitHub & Live App Links -**
- **GitHub Repository:** https://github.com/subornoroychowdhury7-afk/project-1
- **Live Streamlit Predictor App:** https://yes-bank.streamlit.app/
"""))

    cells.append(md("""
# **Problem Statement**

Yes Bank has been in the spotlight since 2018 due to the fraud and governance crisis involving co-founder Rana Kapoor, triggering severe structural volatility and valuation erosion. Using monthly OHLC stock price data (`Date`, `Open`, `High`, `Low`, `Close`) from July 2005 to November 2020, the objective is to build, validate, tune, and explain machine learning models for Yes Bank's monthly closing price while strictly separating **intra-month OHLC estimation** from **genuine 1-month-ahead forecasting**.

> **Dataset Provenance & Research Prototype Disclaimer:** `data/data_YesBank_StockPrices.csv` contains 185 historical monthly NSE Yes Bank OHLC observations (`Jul-2005` to `Nov-2020`) provided with the project brief. All experiments and models here constitute a **research prototype** for evaluation and benchmarking—**not** a live production trading or financial advisory service.

#### **Define Your Business Objective?**

1. **Contemporaneous Fair-Value Benchmarking (Tracks A/B — Estimation Only):** Quantify how intra-month `[Open_t, High_t, Low_t]` bounds map to `Close_t` across multi-scale regimes (`R² = 0.9847`, `MAPE = 8.42%`), clearly noting that `High_t` and `Low_t` are unavailable ahead of month-end.
2. **Genuine Ahead-of-Month Forecasting & Benchmark Honesty (Track C):** Test via both CV and expanding-window walk-forward evaluation whether strictly causal historical ML models outperform Naïve Persistence (`Close_{t-1}`) and Rolling `ARIMA(1,1,1)` during structural governance shocks.
3. **Engineering & MLOps Rigor:** Deliver fail-fast validation, zero-leakage feature pipelines (`Return_Volatility_3M` vs `Close_Level_Std_3M`), `CV_RMSE` model selection, and automated unit tests.
"""))

    cells.append(md("""
# **General Guidelines Followed**
- **Modular & Research-Ready Code:** Reusable data loading, feature engineering, modeling, and plotting logic resides in `src/` with exception handling, docstrings, and zero target leakage.
- **Strict Chronological Discipline:** No random train-test shuffling; `TimeSeriesSplit(n_splits=5)` is used for all hyperparameter searches, and scalers/transformers are fitted strictly on training folds.
- **UBM Visualization Standard:** Every chart explicitly answers *Why picked*, *Insights*, and *Business Impact*.
"""))

    cells.append(md("# ***Let's Begin !***"))
    cells.append(md("## ***1. Know Your Data***"))
    cells.append(md("### Import Libraries"))

    cells.append(code("""
# Google Colab & environment portability bootstrap (checks all project runtime requirements)
import importlib.metadata
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

if not Path("src").exists() or not Path("data/data_YesBank_StockPrices.csv").exists():
    if not Path("project-1").exists():
        subprocess.run(
            ["git", "clone", "https://github.com/subornoroychowdhury7-afk/project-1.git"],
            check=True,
        )
    os.chdir("project-1")

if str(Path(".").resolve()) not in sys.path:
    sys.path.insert(0, str(Path(".").resolve()))

# Verify every runtime requirement used by the pipeline & install if missing or below tested floor
RUNTIME_REQUIREMENTS = [
    ("pandas", "pandas", (2, 0)),
    ("numpy", "numpy", (1, 24)),
    ("matplotlib", "matplotlib", (3, 7)),
    ("seaborn", "seaborn", (0, 12)),
    ("sklearn", "scikit-learn", (1, 3)),
    ("scipy", "scipy", (1, 10)),
    ("statsmodels", "statsmodels", (0, 14)),
    ("xgboost", "xgboost", (1, 7)),
    ("shap", "shap", (0, 42)),
    ("joblib", "joblib", (1, 2)),
]

def _parse_ver_tuple(ver_str: str) -> tuple[int, ...]:
    parts = []
    for token in ver_str.split("."):
        digits = "".join(ch for ch in token if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)

to_install = []
for mod_name, pip_name, min_ver in RUNTIME_REQUIREMENTS:
    if importlib.util.find_spec(mod_name) is None:
        to_install.append(f"{pip_name}>={min_ver[0]}.{min_ver[1]}")
    else:
        inst_ver = _parse_ver_tuple(importlib.metadata.version(pip_name))
        if inst_ver[:2] < min_ver:
            to_install.append(f"{pip_name}>={min_ver[0]}.{min_ver[1]}")

if to_install:
    print(f"Installing missing/outdated runtime requirements: {to_install}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *to_install])

if "google.colab" in sys.modules and Path("requirements.txt").exists():
    req_entries = [
        line.strip()
        for line in Path("requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    print("Colab detected — project requirements.txt reference:", ", ".join(req_entries))

print(
    "Verified runtime dependencies:",
    {pip_name: importlib.metadata.version(pip_name) for _, pip_name, _ in RUNTIME_REQUIREMENTS},
)

# Core data & numerical computation
import json
import logging
import warnings

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import statsmodels.api as sm
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from xgboost import XGBRegressor

# Project modular utilities
from src.data_loader import load_yesbank_data
from src.features import compute_vif, engineer_features, get_feature_sets
from src.modeling import (
    chronological_split,
    compute_regression_metrics,
    evaluate_h1_price_continuity,
    evaluate_model_suite,
    forecast_next_month_close,
    load_model_artifact,
    moving_block_bootstrap_ci,
    save_model_artifact,
    walk_forward_track_c_evaluation,
)
from src.visualization import (
    plot_actual_vs_predicted,
    plot_monthly_candlestick,
    plot_moving_averages,
    plot_naive_baseline_hero,
    set_plot_style,
)

# Global configuration
warnings.filterwarnings("ignore", category=FutureWarning)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
set_plot_style()
pd.set_option("display.max_columns", 50)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

FIG_DIR = Path("outputs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("All libraries and modular src/ utilities imported successfully.")
"""))

    cells.append(md("### Dataset Loading"))
    cells.append(code("""
# Load dataset via fail-fast strict loader (raises ValueError on nulls, duplicates, OHLC violations, or gaps)
DATA_PATH = Path("data/data_YesBank_StockPrices.csv")
try:
    df_raw, data_audit = load_yesbank_data(DATA_PATH, strict=True)
    print("Dataset loaded and passed strict fail-fast validation.")
except Exception as exc:
    logging.error("Data loading/validation failed: %s", exc)
    raise
"""))

    cells.append(md("### Dataset First View"))
    cells.append(code("""
# Inspect first 5 and last 5 chronological records
display(df_raw.head())
display(df_raw.tail())
"""))

    cells.append(md("### Dataset Rows & Columns count"))
    cells.append(code("""
print(f"Rows: {df_raw.shape[0]}, Columns: {df_raw.shape[1]}")
print(f"Date coverage: {data_audit['date_start']} to {data_audit['date_end']}")
"""))

    cells.append(md("### Dataset Information"))
    cells.append(code("""
df_raw.info()
"""))

    cells.append(md("#### Duplicate Values"))
    cells.append(code("""
print(f"Duplicate full rows : {data_audit['duplicate_rows']}")
print(f"Duplicate dates     : {data_audit['duplicate_dates']}")
print(f"Missing month gaps  : {data_audit['missing_month_gaps']}")
print(f"OHLC rule violations: {data_audit['ohlc_violations']}")
"""))

    cells.append(md("#### Missing Values/Null Values"))
    cells.append(code("""
missing_df = pd.DataFrame({
    "Missing_Count": df_raw.isnull().sum(),
    "Missing_Pct": (df_raw.isnull().mean() * 100).round(2),
})
display(missing_df)
"""))

    cells.append(code("""
# Visualizing the missing values (data completeness check)
fig, ax = plt.subplots(figsize=(8, 3.2))
sns.heatmap(df_raw.isnull(), cbar=False, yticklabels=False, cmap="viridis", ax=ax)
ax.set_title("Missing Value Matrix Across All 185 Monthly Records (Zero Nulls Confirmed)")
fig.tight_layout()
fig.savefig(FIG_DIR / "00_missing_values_matrix.png", bbox_inches="tight")
plt.show()
"""))

    cells.append(md("""
### What did you know about your dataset?
- The dataset contains **185 monthly observations** spanning **July 2005 to November 2020** (over 15 years of continuous trading history) with **5 columns** (`Date`, `Open`, `High`, `Low`, `Close`).
- **100% Data Completeness & Consistency:** There are **0 missing/null values**, **0 duplicate rows**, **0 duplicate dates**, **0 missing monthly intervals**, **0 non-positive prices**, and **0 OHLC boundary violations** (`Low <= min(Open, Close)` and `max(Open, Close) <= High` hold for every single month).
- **Data Dictionary Clarification:** The presentation data-description table listed `High`/`Low` as *"in the day"* and contained a template typo on `Close` (*"Occupations of the speaker"*). In the actual dataset, `Open`, `High`, `Low`, and `Close` represent the **monthly** opening, highest, lowest, and closing stock prices of Yes Bank in **INR**.
"""))

    # ------------------------------------------------------------------
    # 2. UNDERSTANDING YOUR VARIABLES
    # ------------------------------------------------------------------
    cells.append(md("## ***2. Understanding Your Variables***"))
    cells.append(code("""
print("Columns:", list(df_raw.columns))
"""))
    cells.append(code("""
desc = df_raw[["Open", "High", "Low", "Close"]].describe().T
desc["skewness"] = df_raw[["Open", "High", "Low", "Close"]].skew()
desc["kurtosis"] = df_raw[["Open", "High", "Low", "Close"]].kurtosis()
display(desc)
"""))

    cells.append(md("""
### Variables Description
| Feature | Role | Description & Statistical Profile |
|---|---|---|
| `Date` | Time Index | Month-Year timestamp (`Jul-05` to `Nov-20`, parsed to `datetime64`), strictly sequential with no gaps. |
| `Open` | Predictor | Monthly opening price (INR). Range: **10.00 to 369.95**, Mean: **105.54**, Median: **62.98**, Skew: **+1.26**. |
| `High` | Predictor | Monthly peak intra-month price (INR). Range: **11.24 to 404.00**, Mean: **116.10**, Median: **72.55**, Skew: **+1.21**. |
| `Low` | Predictor | Monthly trough intra-month price (INR). Range: **5.55 to 345.50**, Mean: **94.95**, Median: **58.00**, Skew: **+1.28**. |
| `Close` | **Target** | Monthly closing price (INR). Range: **9.98 to 367.90**, Mean: **105.21**, Median: **62.54**, Skew: **+1.26**. |
"""))

    cells.append(md("### Check Unique Values for each variable."))
    cells.append(code("""
unique_summary = pd.DataFrame({
    "Dtype": df_raw.dtypes.astype(str),
    "Unique_Count": df_raw.nunique(),
    "Sample_Values": [df_raw[c].head(3).tolist() for c in df_raw.columns],
})
display(unique_summary)
"""))

    # ------------------------------------------------------------------
    # 3. DATA WRANGLING
    # ------------------------------------------------------------------
    cells.append(md("## 3. ***Data Wrangling***"))
    cells.append(md("### Data Wrangling Code"))
    cells.append(code("""
# Engineer strictly causal, non-leaky domain, lag, return-volatility, and regime features
df = engineer_features(df_raw)
print(f"Engineered dataset shape: {df.shape}")
display(df[["Date", "Open", "High", "Low", "Close", "HL_Range", "Mid_Price", "Prev_Close", "MA_3", "Close_Level_Std_3M", "Return_Volatility_3M", "Monthly_Return_Pct", "Regime"]].head(10))
"""))

    cells.append(md("""
### What all manipulations have you done and insights you found?
1. **Chronological Parsing & Sorting:** Converted `Jul-05` string dates to `datetime64` (`%b-%y`) and verified strict monotonic monthly ordering with zero gaps.
2. **Intra-Month Structural Features (Contemporaneous Only):** Computed `HL_Range` (`High - Low`), `HL_Pct_Range` (`(High - Low)/Low`), `Mid_Price` (`(High + Low)/2`), `Open_High_Diff`, `Open_Low_Diff`, and `Open_Position` (`(Open - Low)/HL_Range`).
3. **Strictly Causal Lag & Volatility Indicators:** Shifted all historical features by at least 1 month (`Prev_Close`, `Close_Lag2`, `Close_Lag3`, `MA_3`, `MA_6`, `MA_12`, `Prev_Return_Pct`, `Open_Gap = Open_t - Close_{t-1}`), and cleanly separated **`Close_Level_Std_3M`** (trailing 3-month std of closing price levels in INR) from **`Return_Volatility_3M`** (true trailing 3-month std of historical monthly percentage returns in %).
4. **Regime Labeling:** Marked **September 2018** (`2018-09-01`) as the structural break separating the **Pre-Crisis** era (`158` months) from the **Post-Crisis** era (`27` months).
"""))

    # ------------------------------------------------------------------
    # 4. DATA VISUALIZATION (16 CHARTS FOLLOWING UBM RULE)
    # ------------------------------------------------------------------
    cells.append(md("## ***4. Data Vizualization, Storytelling & Experimenting with charts : Understand the relationships between variables***"))

    # Chart 1
    cells.append(md("#### Chart - 1: Monthly Closing Price Trajectory & Structural Crisis Timeline (Univariate Time-Series)"))
    cells.append(code("""
fig, ax = plt.subplots(figsize=(14, 5.5))
ax.plot(df["Date"], df["Close"], color="#0b5394", linewidth=2.2, label="Monthly Close (INR)")
ax.fill_between(df["Date"], df["Low"], df["High"], color="#6fa8dc", alpha=0.22, label="Monthly High-Low Band")

# Key historical events
peak_idx = df["Close"].idxmax()
ax.scatter(df.loc[peak_idx, "Date"], df.loc[peak_idx, "Close"], color="#1b9e77", s=80, zorder=5)
ax.annotate(
    f"Peak Close: INR {df.loc[peak_idx, 'Close']:.2f} ({df.loc[peak_idx, 'Date'].strftime('%b-%y')})",
    xy=(df.loc[peak_idx, "Date"], df.loc[peak_idx, "Close"]),
    xytext=(pd.Timestamp("2014-01-01"), 365),
    arrowprops=dict(arrowstyle="->", color="#1b9e77", lw=1.3),
    fontsize=10, fontweight="bold", color="#1b9e77",
)

ax.axvline(pd.Timestamp("2018-09-01"), color="#b2182b", linestyle="--", lw=1.6, label="Sep 2018: Rana Kapoor exit / Fraud shock")
ax.axvline(pd.Timestamp("2020-03-01"), color="#6a3d9a", linestyle=":", lw=1.8, label="Mar 2020: RBI Moratorium")
ax.set_title("Chart 1: Yes Bank Monthly Closing Price & High-Low Band (Jul 2005 - Nov 2020)")
ax.set_xlabel("Date")
ax.set_ylabel("Stock Price (INR)")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "01_closing_price_timeline.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
A chronological line chart overlaid with the monthly High-Low trading envelope is the primary univariate view for financial price series, revealing secular growth phases, volatility expansion, and structural breakpoints.
##### 2. What is/are the insight(s) found from the chart?
- Yes Bank compounded steadily from **INR 12.46 (Jul-05)** to a peak close of **INR 367.90 (Jul-18)** (and intra-month high **INR 404.00 in Aug-18**), aside from brief macro pullbacks in **2008 (GFC)** and **2013 (Taper Tantrum)**.
- Following the **Sep 2018** RBI intervention, the stock lost over **96% of its peak value**, dropping to **INR 11.95 by Jul 2020**.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Identifying the exact structural break date prevents treating the 2005-2020 series as stationary or homogeneous, motivating **chronological splitting** and **scale-invariant (log-log) error control** rather than naive global averaging.
"""))

    # Chart 2
    cells.append(md("#### Chart - 2: Monthly OHLC Candlestick Chart (Architecture Requirement)"))
    cells.append(code("""
fig = plot_monthly_candlestick(df, save_path=FIG_DIR / "02_monthly_candlestick.png")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Explicitly specified in the Project Architecture diagram, a candlestick chart displays `Open`, `High`, `Low`, and `Close` simultaneously, highlighting bullish vs. bearish months and extreme intra-month wicks.
##### 2. What is/are the insight(s) found from the chart?
- Between **2014 and mid-2018**, green (bullish) candles dominate with narrow lower wicks, reflecting sustained institutional accumulation.
- Starting **Sep 2018**, massive red (bearish) candles with elongated wicks appear—most notably Sep 2018 (`Open 347.20 -> Close 183.45`) and Apr 2019 (`Open 277.00 -> Close 168.00`)—signaling panic liquidation.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Long upper/lower wicks demonstrate that `High - Low` range carries acute risk information; risk desks can trigger margin or exposure limits when candle body-to-wick ratios collapse.
"""))

    # Chart 3
    cells.append(md("#### Chart - 3: Closing Price with 3M, 6M, and 12M Moving Averages (Architecture Requirement)"))
    cells.append(code("""
fig = plot_moving_averages(df, save_path=FIG_DIR / "03_moving_averages.png")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Requested by the Project Architecture (`Moving average over the period`), overlaying 3M, 6M, and 12M moving averages separates short-term momentum from medium-term trend reversals.
##### 2. What is/are the insight(s) found from the chart?
- Throughout **2014–2017**, `Close > 3M MA > 6M MA > 12M MA` confirmed a textbook secular bull market.
- In **Sep–Oct 2018**, the 3M MA crossed decisively below the 6M and 12M MAs ("death cross"), accurately signaling a prolonged multi-year downtrend where `Close` rarely recovered above even the 3M MA.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Trailing moving averages (`MA_3`, `MA_6`, `MA_12`) serve as strong, strictly causal predictors for 1-month-ahead forecasting and systematic trend-following risk filters.
"""))

    # Chart 4
    cells.append(md("#### Chart - 4: Univariate Distribution of Target Variable `Close`"))
    cells.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.histplot(df["Close"], bins=25, kde=True, color="#1f78b4", ax=axes[0])
axes[0].axvline(df["Close"].mean(), color="#e31a1c", linestyle="--", label=f"Mean: {df['Close'].mean():.2f}")
axes[0].axvline(df["Close"].median(), color="#33a02c", linestyle="-.", label=f"Median: {df['Close'].median():.2f}")
axes[0].set_title("Distribution of Monthly Close Price (INR)")
axes[0].set_xlabel("Close Price (INR)")
axes[0].legend()

sns.ecdfplot(df["Close"], color="#6a3d9a", linewidth=2, ax=axes[1])
axes[1].set_title("Empirical CDF of Close Price (Right-Skewed Multi-Scale)")
axes[1].set_xlabel("Close Price (INR)")
axes[1].set_ylabel("Cumulative Proportion")
fig.tight_layout()
fig.savefig(FIG_DIR / "04_close_distribution.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Inspecting the target variable's histogram, KDE, and ECDF is mandatory in regression to detect skewness, multi-modality, and scale range before modeling.
##### 2. What is/are the insight(s) found from the chart?
- `Close` is **heavily right-skewed** (skewness = **+1.26**): **50% of all months closed below INR 62.54**, whereas the mean is pulled up to **INR 105.21** by the 2016–2018 rally above INR 250–368.
##### 3. Will the gained insights help creating a positive business impact?
Yes. A 37x dynamic range (`INR 9.98 to 367.90`) means standard RMSE penalizes a INR 10 error at INR 350 equally to a INR 10 error at INR 12—even though the latter is an 83% relative error! This motivates evaluating **MAPE** and **Log-Log conditioning**.
"""))

    # Chart 5
    cells.append(md("#### Chart - 5: Target Feature Conditioning — Raw `Close` vs `log1p(Close)` (Architecture Requirement)"))
    cells.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
log_close = np.log1p(df["Close"])
sns.histplot(df["Close"], bins=24, kde=True, color="#d95f02", ax=axes[0])
axes[0].set_title(f"Raw Close (Skewness = {df['Close'].skew():.2f})")
axes[0].set_xlabel("Close (INR)")

sns.histplot(log_close, bins=24, kde=True, color="#1b9e77", ax=axes[1])
axes[1].set_title(f"Log1p(Close) Conditioned (Skewness = {log_close.skew():.2f})")
axes[1].set_xlabel("log1p(Close)")
fig.tight_layout()
fig.savefig(FIG_DIR / "05_target_conditioning_log1p.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
The Project Architecture explicitly includes **Target Feature conditioning**. Comparing raw `Close` vs `log1p(Close)` verifies whether log transformation reduces skewness and stabilizes variance.
##### 2. What is/are the insight(s) found from the chart?
- `log1p(Close)` collapses skewness from **+1.26** down to **+0.02** (near-zero skewness!), creating a clean, bounded distribution.
- Importantly, because `Close` is linearly proportional to `Open, High, Low`, applying `log1p` to **both** features and target (`Log-Log Ridge`) preserves linearity while dramatically stabilizing relative percentage error across price scales.
##### 3. Will the gained insights help creating a positive business impact?
Yes. In our later modeling experiments, Log-Log conditioning cuts **Test MAPE from 11.88% down to 8.42%**, preventing catastrophic percentage mispricing when the stock trades in the INR 12-30 penny-stock zone.
"""))

    # Chart 6
    cells.append(md("#### Chart - 6: Outlier & Dispersion Analysis Across OHLC & Range Variables (Univariate)"))
    cells.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
sns.boxplot(data=df[["Open", "High", "Low", "Close"]], palette="Set2", ax=axes[0])
axes[0].set_title("OHLC Price Boxplots (Upper Tail = 2017-2018 Bubble Era)")
axes[0].set_ylabel("Price (INR)")

sns.boxplot(x=df["HL_Range"], color="#e78ac3", ax=axes[1])
axes[1].set_title(f"Intra-Month High-Low Range (Max = INR {df['HL_Range'].max():.2f} in Sep-18)")
axes[1].set_xlabel("High - Low (INR)")
fig.tight_layout()
fig.savefig(FIG_DIR / "06_ohlc_outliers_boxplots.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Boxplots satisfy the rubric's outlier inspection requirement and quantify IQR fences vs upper-tail values.
##### 2. What is/are the insight(s) found from the chart?
- Values above ~INR 330 on OHLC and ~INR 54 on `HL_Range` appear as statistical IQR outliers—**yet every single one corresponds to real, verified 2017–2019 market episodes** (e.g., Sep 2018 had `HL_Range = INR 183.85`).
##### 3. Will the gained insights help creating a positive business impact?
Yes. Capping or dropping these legitimate crisis/peak observations would blind the model to the exact 2018 fraud volatility we are asked to study. We therefore **retain all 185 observations** and handle scale via regularization and log-log conditioning.
"""))

    # Chart 7
    cells.append(md("#### Chart - 7: Monthly Return (%) Volatility & Extreme Shock Months (Univariate)"))
    cells.append(code("""
ret_df = df.dropna(subset=["Monthly_Return_Pct"]).copy()
colors = np.where(ret_df["Monthly_Return_Pct"] >= 0, "#1b9e77", "#d95f02")
fig, ax = plt.subplots(figsize=(14, 4.8))
ax.bar(ret_df["Date"], ret_df["Monthly_Return_Pct"], width=22, color=colors, alpha=0.85)
ax.axhline(0, color="black", linewidth=0.9)
ax.axvline(pd.Timestamp("2018-09-01"), color="#b2182b", linestyle="--", lw=1.4, label="Sep 2018 Crisis Onset")

# Annotate top crashes & bounce
for dt_str, lbl in [("2018-09-01", "Sep-18: -46.6%"), ("2020-07-01", "Jul-20: -53.3%"), ("2019-10-01", "Oct-19: +70.0%")]:
    row = ret_df.loc[ret_df["Date"] == pd.Timestamp(dt_str)].iloc[0]
    offset_y = -8 if row["Monthly_Return_Pct"] < 0 else 5
    ax.annotate(lbl, (row["Date"], row["Monthly_Return_Pct"]), xytext=(0, offset_y), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")

ax.set_title("Chart 7: Monthly Percentage Return (%) Over Time")
ax.set_xlabel("Date")
ax.set_ylabel("Monthly Return (%)")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "07_monthly_returns_shocks.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Price levels conceal percentage shocks at lower price bases; plotting monthly returns exposes tail-risk asymmetry across time.
##### 2. What is/are the insight(s) found from the chart?
- Pre-2018 returns cluster mostly within `[-15%, +20%]`, whereas post-2018 exhibits massive whipsaws: **-46.58% (Sep-18)**, **-38.92% (Apr-19)**, **+69.96% (Oct-19)**, and **-53.32% (Jul-20)**.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Confirms severe **volatility clustering** after governance shocks, justifying dynamic risk limits and cautioning against trusting unadjusted historical return averages.
"""))

    # Chart 8
    cells.append(md("#### Chart - 8: Is `Close(n)` Correlated to `Open(n+1)`? (Descriptive Price Continuity)"))
    cells.append(code("""
h1_df = df[["Prev_Close", "Open", "Regime"]].dropna()
r_val = float(stats.pearsonr(h1_df["Prev_Close"], h1_df["Open"]).statistic)

fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(data=h1_df, x="Prev_Close", y="Open", hue="Regime", palette=["#1f78b4", "#e31a1c"], alpha=0.8, s=55, ax=ax)
lims = [0, 390]
ax.plot(lims, lims, "k--", lw=1.3, label="Identity Line (Open_{n+1} = Close_n)")
ax.set_title(f"Chart 8: Prior Close(n) vs Next Open(n+1) [Descriptive r = {r_val:.5f}]")
ax.set_xlabel("Previous Month Close Price: Close(n) [INR]")
ax.set_ylabel("Current Month Open Price: Open(n+1) [INR]")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "08_prev_close_vs_next_open.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Directly explores the Project Architecture question: *"Is Closing price of the nth day [month] correlated to the opening price of n+1th day [month]?"*
##### 2. What is/are the insight(s) found from the chart?
- Points lie almost identically along the $y=x$ diagonal (**descriptive Pearson $r = 0.99995$**) across both Pre-Crisis and Post-Crisis regimes. Because price levels carry strong serial dependence, Section 5 pairs this descriptive continuity check with formal stationary inference on opening gaps and returns.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Knowing `Open_{t}` at the start of month *t* tracks `Close_{t-1}` closely (`Open_Gap` averages near zero with occasional news gaps), making `Open_t` a clean month-start reference—while remembering that formal time-series tests must operate on stationary differences rather than raw trending price levels.
"""))

    # Chart 9
    cells.append(md("#### Chart - 9: Bivariate Linear Relationships — `Open`, `High`, `Low` vs `Close`"))
    cells.append(code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, col, color in zip(axes, ["Open", "High", "Low"], ["#1f78b4", "#33a02c", "#ff7f00"]):
    sns.regplot(x=df[col], y=df["Close"], scatter_kws={"alpha": 0.65, "s": 35, "color": color}, line_kws={"color": "#111111", "lw": 1.6}, ax=ax)
    corr = df[col].corr(df["Close"])
    ax.set_title(f"{col} vs Close (r = {corr:.4f})")
    ax.set_xlabel(f"{col} (INR)")
    ax.set_ylabel("Close (INR)")
fig.tight_layout()
fig.savefig(FIG_DIR / "09_ohl_vs_close_regplots.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Regression scatter plots evaluate linearity, homoscedasticity, and correlation strength between each primary OHLC predictor and the target `Close`.
##### 2. What is/are the insight(s) found from the chart?
- All three features show near-perfect positive linear relationships with `Close`: **`Low` ($r=0.9954$)**, **`High` ($r=0.9851$)**, and **`Open` ($r=0.9780$)**—with wider dispersion (heteroscedasticity) at prices above INR 150.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Strong linear geometry explains why regularized linear models (Ridge/Lasso) outperform tree ensembles on out-of-sample extrapolation, while heteroscedasticity at high prices explains why `Log-Log` scaling improves relative accuracy.
"""))

    # Chart 10
    cells.append(md("#### Chart - 10: Pre-Crisis vs Post-Crisis Regime Shift (Impact of Rana Kapoor Fraud News)"))
    cells.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.boxplot(data=df.dropna(subset=["Monthly_Return_Pct"]), x="Regime", y="Monthly_Return_Pct", palette=["#2b8cbe", "#de2d26"], ax=axes[0])
axes[0].axhline(0, color="black", linestyle="--", lw=1)
axes[0].set_title("Monthly Return (%) by Crisis Regime")
axes[0].set_xlabel("")
axes[0].set_ylabel("Monthly Return (%)")
axes[0].tick_params(axis="x", rotation=10)

sns.boxplot(data=df, x="Regime", y="HL_Pct_Range", palette=["#2b8cbe", "#de2d26"], ax=axes[1])
axes[1].set_title("Relative Intra-Month Volatility: (High - Low) / Low")
axes[1].set_xlabel("")
axes[1].set_ylabel("Relative Range Ratio")
axes[1].tick_params(axis="x", rotation=10)
fig.tight_layout()
fig.savefig(FIG_DIR / "10_crisis_regime_comparison.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Directly investigates the Architecture question: *"Do you think the stock price gets affected by social news?"* using Bivariate (Numerical vs. Categorical Regime) boxplots.
##### 2. What is/are the insight(s) found from the chart?
- **Pre-Crisis** median monthly return is **+2.85%** with mean relative intra-month range of **24.2%** of the monthly low.
- **Post-Crisis** median monthly return plunges to **-8.49%** while relative intra-month range quadruples to **105.6%** (peaking near `14.8x` in March 2020 when `Low=5.55, High=87.95`).
##### 3. Will the gained insights help creating a positive business impact?
Yes. Proves quantitatively that governance/fraud news induces a permanent regime shift in return drift and volatility, meaning static models trained solely on pre-crisis growth cannot predict exogenous crash timing without sentiment/news features.
"""))

    # Chart 11
    cells.append(md("#### Chart - 11: Calendar Seasonality — Average Monthly Return & Close by Calendar Month"))
    cells.append(code("""
month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
df["Month_Name"] = df["Date"].dt.strftime("%b")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

sns.barplot(data=df.dropna(subset=["Monthly_Return_Pct"]), x="Month_Name", y="Monthly_Return_Pct", order=month_order, color="#4c72b0", errorbar=("ci", 68), ax=axes[0])
axes[0].axhline(0, color="black", lw=1)
axes[0].set_title("Mean Monthly Return (%) by Calendar Month (+/- SE)")
axes[0].set_xlabel("Calendar Month")
axes[0].set_ylabel("Mean Return (%)")

yearly = df.groupby("Year")["Close"].mean().reset_index()
sns.barplot(data=yearly, x="Year", y="Close", color="#55a868", ax=axes[1])
axes[1].set_title("Average Annual Closing Price (2005 - 2020)")
axes[1].set_xlabel("Year")
axes[1].set_ylabel("Mean Close (INR)")
axes[1].tick_params(axis="x", rotation=45)
fig.tight_layout()
fig.savefig(FIG_DIR / "11_seasonality_and_yearly_trend.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Tests whether calendar seasonality (e.g., earnings quarters, fiscal year-end in March/April) or secular annual cycles drive Yes Bank's stock price.
##### 2. What is/are the insight(s) found from the chart?
- **Annual trend dominates seasonality:** Average `Close` climbed steadily from 2005 to peak in **2018 (INR 276.68 avg)** before collapsing in 2019–2020.
- Calendar months show wide error bars—no single month guarantees positive returns, though March/April show elevated dispersion due to fiscal year-end RBI audit disclosures (e.g., Apr 2019).
##### 3. Will the gained insights help creating a positive business impact?
Yes. Prevents overfitting to spurious calendar-month patterns; cyclical `Month_Sin`/`Month_Cos` encodings add mild seasonal context only when paired with momentum lags.
"""))

    # Chart 12
    cells.append(md("#### Chart - 12: Intra-Month Range (`HL_Range`) vs Price-Level Dispersion (`Close_Level_Std_3M`) & Return Volatility (`Return_Volatility_3M`)"))
    cells.append(code("""
fig, ax1 = plt.subplots(figsize=(14, 4.8))
ax1.plot(df["Date"], df["HL_Range"], color="#d95f02", lw=1.8, label="Intra-Month High-Low Range (INR)")
ax1.plot(df["Date"], df["Close_Level_Std_3M"], color="#7570b3", lw=1.8, linestyle="--", label="Trailing 3M Close Level Std Dev (INR)")
ax1.set_ylabel("INR Dispersion / Range")
ax2 = ax1.twinx()
ax2.plot(df["Date"], df["Return_Volatility_3M"], color="#1b9e77", lw=1.6, linestyle=":", label="Trailing 3M Return Volatility (% std)")
ax2.set_ylabel("Return Volatility (%)", color="#1b9e77")
ax1.axvline(pd.Timestamp("2018-09-01"), color="#b2182b", linestyle="--", lw=1.4, label="Sep 2018 Crisis Onset")
ax1.set_title("Chart 12: Price-Level Dispersion vs True Historical Return Volatility (3M)")
ax1.set_xlabel("Date")
l1, lb1 = ax1.get_legend_handles_labels()
l2, lb2 = ax2.get_legend_handles_labels()
ax1.legend(l1 + l2, lb1 + lb2, loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "12_volatility_clustering.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Contrasts absolute rupee dispersion (`Close_Level_Std_3M` & `HL_Range`) against scale-free financial return volatility (`Return_Volatility_3M`).
##### 2. What is/are the insight(s) found from the chart?
- Absolute INR dispersion peaked around 2018 when the share price was ₹300–400, whereas **true return volatility (`Return_Volatility_3M`) surged sharply during 2019–2020 (>35% monthly return std)** even as the share price fell below ₹50.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Separating `Return_Volatility_3M` from `Close_Level_Std_3M` prevents confusing high share price with high percentage risk.
"""))

    # Chart 13
    cells.append(md("#### Chart - 13: Multivariate Relationship — `Mid_Price` vs `Close` by `Regime` & Relative Volatility"))
    cells.append(code("""
fig, ax = plt.subplots(figsize=(9, 6))
scatter = sns.scatterplot(
    data=df,
    x="Mid_Price",
    y="Close",
    hue="Regime",
    size="HL_Pct_Range",
    sizes=(30, 320),
    alpha=0.78,
    palette=["#1f78b4", "#e31a1c"],
    ax=ax,
)
ax.plot([0, 390], [0, 390], "k--", lw=1.2, label="y = x (Close = Mid_Price)")
ax.set_title("Chart 13: Mid_Price vs Close Sized by Relative Volatility (HL_Pct_Range)")
ax.set_xlabel("Intra-Month Mid_Price = (High + Low) / 2 [INR]")
ax.set_ylabel("Close Price (INR)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "13_multivariate_midprice_regime.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
A 4-dimensional multivariate scatter (`Mid_Price`, `Close`, `Regime` color, `HL_Pct_Range` bubble size) evaluates how well the High-Low midpoint approximates `Close` across calm vs. crisis months.
##### 2. What is/are the insight(s) found from the chart?
- `Mid_Price` tracks `Close` tightly across the entire INR 10–370 range, while large bubbles (high relative volatility) cluster heavily in the **Post-Crisis** regime near the lower-left and mid-range drop zones.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Confirms `Mid_Price` as a single low-VIF summary feature (`VIF = 1.86`) that captures 97%+ of target variance without `Open`/`High`/`Low` collinearity.
"""))

    # Chart 14
    cells.append(md("#### Chart - 14 - Correlation Heatmap (Multivariate)"))
    cells.append(code("""
corr_cols = ["Open", "High", "Low", "Close", "Mid_Price", "HL_Range", "Open_Position", "Prev_Close", "MA_3", "Open_Gap", "Close_Level_Std_3M", "Return_Volatility_3M"]
corr_mat = df[corr_cols].corr()

fig, ax = plt.subplots(figsize=(11, 8.5))
mask = np.triu(np.ones_like(corr_mat, dtype=bool))
sns.heatmap(corr_mat, mask=mask, annot=True, fmt=".3f", cmap="RdBu_r", center=0, linewidths=0.5, ax=ax)
ax.set_title("Chart 14: Lower-Triangular Correlation Heatmap (OHLC + Engineered Features)")
fig.tight_layout()
fig.savefig(FIG_DIR / "14_correlation_heatmap.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Required by both the template and rubrics (`Finding Correlation in Variables - Weightage 10`), the correlation heatmap reveals predictor-target signal strength alongside inter-predictor multicollinearity.
##### 2. What is/are the insight(s) found from the chart?
- `Open`, `High`, `Low`, `Mid_Price`, `Prev_Close`, and `MA_3` all correlate at **$r > 0.96$** with `Close`—**and also at $r > 0.97$ with each other**, signaling severe multicollinearity in unregularized OLS!
- Conversely, `Open_Position` ($r = -0.05$) and `Open_Gap` ($r = 0.03$) are nearly orthogonal, offering independent directional cues.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Directly motivates **L2 Ridge / L1 Lasso regularization** (Track A) and **decollinearized orthogonal feature engineering** (Track B) rather than unregularized OLS alone.
"""))

    # Chart 15
    cells.append(md("#### Chart - 15 - Pair Plot (Multivariate)"))
    cells.append(code("""
pair_fig = sns.pairplot(
    df[["Open", "High", "Low", "Close", "HL_Range", "Regime"]],
    hue="Regime",
    palette=["#1f78b4", "#e31a1c"],
    plot_kws={"alpha": 0.65, "s": 30},
    diag_kind="kde",
)
pair_fig.fig.suptitle("Chart 15: Multivariate Pair Plot by Crisis Regime", y=1.02, fontweight="bold")
pair_fig.savefig(FIG_DIR / "15_pairplot_regime.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Required by the template, a regime-hued pair plot exposes joint bivariate manifolds and marginal KDE differences across Pre-Crisis and Post-Crisis eras.
##### 2. What is/are the insight(s) found from the chart?
- Joint relationships between `Open`, `High`, `Low`, and `Close` remain tightly linear in both regimes, whereas `HL_Range` exhibits a distinct steeper slope relative to price in the Post-Crisis regime.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Confirms that a single linear hyperplane generalizes well across regimes for OHLC regression, while regime-conditioned volatility differentiates risk profiles.
"""))

    # Chart 16
    cells.append(md("#### Chart - 16: Multicollinearity Audit — VIF Before vs After Feature Decollinearization (Architecture Requirement)"))
    cells.append(code("""
fsets = get_feature_sets()
vif_base = compute_vif(df, fsets["ohlc_base"])
vif_decol = compute_vif(df, fsets["ohlc_decollinearized"])

display(vif_base)
display(vif_decol)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
sns.barplot(data=vif_base, x="VIF", y="Feature", palette="Reds_r", ax=axes[0])
axes[0].axvline(10, color="black", linestyle="--", label="VIF = 10 Threshold")
axes[0].set_title("Base OHLC Features (Severe Multicollinearity)")
axes[0].legend()

sns.barplot(data=vif_decol, x="VIF", y="Feature", palette="Greens_r", ax=axes[1])
axes[1].axvline(10, color="black", linestyle="--", label="VIF = 10 Threshold")
axes[1].set_xlim(0, 12)
axes[1].set_title("Decollinearized Features (All VIF < 1.80)")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "16_vif_multicollinearity.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Directly implements **Removing Multicollinearity** from the Project Architecture diagram by contrasting Variance Inflation Factors (VIF).
##### 2. What is/are the insight(s) found from the chart?
- Base OHLC predictors exhibit extreme multicollinearity: **`Open` VIF = 81.93**, **`High` VIF = 79.20**, **`Low` VIF = 34.56** (all far above the standard threshold of 10).
- Transforming them into `Mid_Price`, `HL_Range`, `Open_Position`, `Open_Gap`, and `Return_Volatility_3M` slashes **every VIF below 1.80** (`HL_Range = 1.79`)!
##### 3. Will the gained insights help creating a positive business impact?
Yes. Gives stakeholders two clean choices: keep interpretable low-VIF drivers (`Track B`, VIF < 1.80) for causal attribution, or use **L2 Ridge / Log-Log Ridge** on `Open, High, Low` (`Track A`) for contemporaneous estimation.
"""))

    # Chart 17
    cells.append(md("#### Chart - 17: Historical Maximum Drawdown ('Underwater') Curve from Running Peak (Univariate Risk)"))
    cells.append(code("""
running_peak = df["Close"].cummax()
drawdown_pct = ((df["Close"] - running_peak) / running_peak) * 100.0
max_dd = drawdown_pct.min()
max_dd_date = df.loc[drawdown_pct.idxmin(), "Date"].strftime("%b-%Y")

fig, ax = plt.subplots(figsize=(14, 4.5))
ax.fill_between(df["Date"], drawdown_pct, 0, color="#cb181d", alpha=0.35)
ax.plot(df["Date"], drawdown_pct, color="#a50f15", lw=1.8, label="Drawdown from Running Peak (%)")
ax.axvline(pd.Timestamp("2018-09-01"), color="#111111", linestyle="--", lw=1.3, label="Sep 2018 Crisis Onset")
ax.annotate(
    f"Max Drawdown: {max_dd:.2f}% ({max_dd_date})",
    xy=(df.loc[drawdown_pct.idxmin(), "Date"], max_dd),
    xytext=(pd.Timestamp("2013-06-01"), -85),
    arrowprops=dict(arrowstyle="->", color="#a50f15", lw=1.3),
    fontsize=10, fontweight="bold", color="#a50f15",
)
ax.set_title("Chart 17: Yes Bank Underwater Drawdown Curve (Jul 2005 - Nov 2020)")
ax.set_xlabel("Date")
ax.set_ylabel("Drawdown (%)")
ax.legend(loc="lower left")
fig.tight_layout()
fig.savefig(FIG_DIR / "16b_underwater_drawdown.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
An underwater drawdown chart quantifies cumulative capital erosion from prior highs—essential for institutional banking risk teams beyond point-in-time returns.
##### 2. What is/are the insight(s) found from the chart?
- Prior to 2018, Yes Bank recovered rapidly from the 2008 GFC (`~-80%`) and 2013 taper tantrum (`~-53%`) to hit new peaks.
- After 2018, Yes Bank suffered a persistent, unrecovered **`-96.75%`** drawdown (`INR 367.90 -> INR 11.95` in Jul 2020).
##### 3. Will the gained insights help creating a positive business impact?
Yes. Confirms that post-2018 price decline is a permanent structural impairment rather than a cyclical dip, warning against mean-reversion assumptions.
"""))

    # Chart 18
    cells.append(md("#### Chart - 18: Autocorrelation (ACF) & Partial Autocorrelation (PACF) of `Close` vs Log-Returns (Bivariate Temporal)"))
    cells.append(code("""
log_returns = np.log(df["Close"]).diff().dropna()
fig, axes = plt.subplots(2, 2, figsize=(13, 7))
plot_acf(df["Close"], lags=24, ax=axes[0, 0], color="#1f78b4")
axes[0, 0].set_title("ACF: Raw Close Price (Slow Decay -> Non-Stationary)")
plot_pacf(df["Close"], lags=24, ax=axes[0, 1], color="#1f78b4", method="ywm")
axes[0, 1].set_title("PACF: Raw Close Price (Dominant Lag-1 Spike)")

plot_acf(log_returns, lags=24, ax=axes[1, 0], color="#1b9e77")
axes[1, 0].set_title("ACF: Log-Returns Δln(Close) (Stationary)")
plot_pacf(log_returns, lags=24, ax=axes[1, 1], color="#1b9e77", method="ywm")
axes[1, 1].set_title("PACF: Log-Returns Δln(Close)")
fig.tight_layout()
fig.savefig(FIG_DIR / "16c_acf_pacf_correlograms.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
ACF and PACF plots diagnose serial dependence and lag structure for both ARIMA and autoregressive ML feature design.
##### 2. What is/are the insight(s) found from the chart?
- Raw `Close` exhibits slow ACF decay with a sharp **Lag-1 PACF spike near 1.0**, confirming random-walk behavior.
- Differenced log-returns fall almost entirely within 95% confidence bands, confirming stationarity and supporting `ARIMA(1,1,1)` / short-lag (`Lag 1–3`) predictors.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Directly guides lag horizon selection (`Close_Lag1..3`, `MA_3`) and proves why pure ARIMA approximates a random walk during shock regimes.
"""))

    # Chart 19
    cells.append(md("#### Chart - 19: Intra-Month Candle Body Return (`Open -> Close`) vs Relative Volatility by Regime (Bivariate)"))
    cells.append(code("""
fig, ax = plt.subplots(figsize=(9, 5.5))
sns.scatterplot(
    data=df,
    x="HL_Pct_Range",
    y="OC_Return_Pct",
    hue="Regime",
    palette=["#1f78b4", "#e31a1c"],
    alpha=0.8,
    s=60,
    ax=ax,
)
ax.axhline(0, color="black", linestyle="--", lw=1)
ax.axvline(0.5, color="#6a3d9a", linestyle=":", lw=1.4, label="Proposed Illustrative Threshold (HL_Pct_Range = 0.50)")
ax.set_title("Chart 19: Open-to-Close Candle Return (%) vs Relative Volatility Ratio")
ax.set_xlabel("Relative Volatility: (High - Low) / Low")
ax.set_ylabel("Intra-Month Return: (Close - Open) / Open [%]")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(FIG_DIR / "16d_candle_return_vs_volatility.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Explores whether high intra-month volatility correlates with bearish (`Close < Open`) or bullish (`Close > Open`) candle bodies across market regimes.
##### 2. What is/are the insight(s) found from the chart?
- Pre-Crisis months cluster mostly inside `HL_Pct_Range < 0.50`, whereas Post-Crisis months frequently spread well past `0.50` (reaching `14.8x` in Mar 2020 with a `-36.2%` candle body drop).
##### 3. Will the gained insights help creating a positive business impact?
Yes, as an exploratory risk indicator—identifying `HL_Pct_Range > 0.50` as a **proposed heuristic starting point** that would require formal out-of-sample backtesting and risk-committee calibration before operational alert use.
"""))

    # Chart 20
    cells.append(md("#### Chart - 20: Rolling 12-Month Return vs Volatility Risk-Return Profile (Multivariate Time-Series)"))
    cells.append(code("""
roll_ret_mean = df["Monthly_Return_Pct"].rolling(12).mean()
roll_ret_std = df["Monthly_Return_Pct"].rolling(12).std()

fig, ax1 = plt.subplots(figsize=(14, 4.8))
ax1.plot(df["Date"], roll_ret_mean, color="#1b9e77", lw=2.0, label="Rolling 12M Mean Monthly Return (%)")
ax1.axhline(0, color="black", linestyle="--", lw=1)
ax1.set_ylabel("Rolling 12M Mean Return (%)", color="#1b9e77")
ax1.tick_params(axis="y", labelcolor="#1b9e77")

ax2 = ax1.twinx()
ax2.plot(df["Date"], roll_ret_std, color="#d95f02", lw=1.8, linestyle="-.", label="Rolling 12M Return Volatility (%)")
ax2.set_ylabel("Rolling 12M Return Std Dev (%)", color="#d95f02")
ax2.tick_params(axis="y", labelcolor="#d95f02")

ax1.axvline(pd.Timestamp("2018-09-01"), color="#b2182b", linestyle=":", lw=1.6)
ax1.set_title("Chart 20: Rolling 12-Month Mean Return vs Return Volatility (2006 - 2020)")
ax1.set_xlabel("Date")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "16e_rolling_risk_return.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Dual-axis rolling risk-return tracking shows how reward-to-risk deteriorated dynamically from the 2014-2017 golden era into the 2018-2020 distress period.
##### 2. What is/are the insight(s) found from the chart?
- Rolling 12M mean return turned deeply negative (`-15%`/mo average) right as rolling 12M volatility exploded past **`30%`/mo** in 2019–2020—the exact inverse of healthy risk-adjusted compounding.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Gives portfolio risk managers an immediate trailing metric to de-risk exposure whenever trailing 12M return flips negative alongside rising volatility.
"""))

    # ------------------------------------------------------------------
    # 5. HYPOTHESIS TESTING
    # ------------------------------------------------------------------
    cells.append(md("## ***5. Hypothesis Testing***"))
    cells.append(md("""
Based on our exploratory charts and the Project Architecture questions, we formally test three statistical hypotheses at significance level $\\alpha = 0.05$.
"""))

    cells.append(md("""
### Hypothetical Statement - 1
#### 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.
- **Methodological Qualification on Trending Price Levels:** Both `Close(n)` and `Open(n+1)` are non-stationary price-level series with strong serial time dependence (`Close` ADF $p = 0.3291$). Ordinary Pearson/Spearman correlation $p$-values assume i.i.d. observations and therefore cannot be treated as strong inferential evidence on trending price levels. Accordingly, level correlations (`r = 0.99995, rho = 0.99981`) are reported strictly as a **descriptive continuity finding**, while formal inference operates on **stationary opening gaps** and **stationary return changes**:
- **$H_0$ (Null Hypothesis):** After differencing to stationary returns (`Prev_Close_Return_Pct` vs. `Open_Return_Pct`), month-end close changes do not carry linearly into month-open returns ($\\beta_{\\text{HAC}} = 0$, zero block-permuted dependence), and opening gaps (`Open_Gap_Pct`) exhibit no bounded continuity relative to monthly return volatility.
- **$H_1$ (Alternate Hypothesis):** Stationary month-over-month return continuity holds significantly under autocorrelation-robust Newey-West HAC, moving-block bootstrap, and block-permutation inference ($\\beta_{\\text{HAC}} > 0$), while month-boundary opening gaps remain small and stationary.
#### 2. Perform an appropriate statistical test.
"""))
    cells.append(code("""
h1_stats = evaluate_h1_price_continuity(df, block_size=3, n_boot=2000, seed=42)

print("=== H1: DESCRIPTIVE LEVEL CONTINUITY (NON-STATIONARY SERIES) ===")
print(
    f"Prev_Close vs Open (n={h1_stats['n_level_obs']}): "
    f"Pearson r={h1_stats['level_pearson_r_descriptive']:.6f}, "
    f"Spearman rho={h1_stats['level_spearman_rho_descriptive']:.6f} "
    "(descriptive continuity only; naive i.i.d. level p-values omitted)"
)

print("\\n=== H1: STATIONARY OPENING-GAP & RETURN-SCALE INFERENCE ===")
print(
    f"Open Gap % ((Open_t - Close_{{t-1}})/Close_{{t-1}}): ADF={h1_stats['adf_open_gap_stat']:.4f} "
    f"(p={h1_stats['adf_open_gap_pvalue']:.2e}), mean={h1_stats['open_gap_pct_mean']:+.4f}%, "
    f"std={h1_stats['open_gap_pct_std']:.4f}% vs Close monthly return std={h1_stats['monthly_return_pct_std']:.4f}% "
    f"({h1_stats['gap_to_monthly_variance_pct']:.2f}% of total monthly return variance)"
)
print(
    f"Open Gap % Newey-West HAC (maxlags=3) SE={h1_stats['hac_open_gap_mean_se']:.4f}%, "
    f"p={h1_stats['hac_open_gap_mean_pvalue']:.2e} | Block-Boot 95% CI={h1_stats['block_boot_open_gap_mean_95_ci']} | "
    f"Prior-return spillover HAC p={h1_stats['hac_gap_on_prev_return_pvalue']:.4f}"
)
print(
    f"Return Continuity (Prev_Close_Return % vs Open_Return %, n={h1_stats['n_return_obs']}): "
    f"Open_Return ADF={h1_stats['adf_open_return_stat']:.4f} (p={h1_stats['adf_open_return_pvalue']:.2e}) | "
    f"r={h1_stats['return_pearson_r']:.6f} (rho={h1_stats['return_spearman_rho']:.6f}), "
    f"Block-Boot (b=3) 95% CI={h1_stats['block_boot_return_r_95_ci']}"
)
print(
    f"Newey-West HAC OLS (Open_Return ~ Prev_Close_Return): slope={h1_stats['hac_return_slope']:.4f}, "
    f"HAC SE={h1_stats['hac_return_se']:.4f}, t={h1_stats['hac_return_t']:.2f}, "
    f"Block-Permutation (b=3, 2000 draws) p={h1_stats['block_perm_return_pvalue']:.4f}"
)
print("Decision:", "REJECT H0 under stationary HAC & block-permutation tests (return & gap continuity confirmed)" if h1_stats["block_perm_return_pvalue"] < 0.05 else "FAIL TO REJECT H0")
"""))
    cells.append(md("""
##### Which statistical test have you done to obtain P-Value?
1. **Descriptive Price-Level Check (Qualified):** `Pearson r = 0.999949` and `Spearman rho = 0.999812` describe empirical proximity along $y=x$ without claiming inferential $p$-values from non-stationary levels.
2. **Stationary Opening-Gap Tests (`Open_Gap_Pct`):** ADF stationarity (`-10.44, p = 1.49e-18`), Newey-West HAC mean inference (`mean = +0.44%, SE = 0.0868%, p = 4.03e-7`), Moving Block Bootstrap (`b=3`, 95% CI `[+0.27%, +0.62%]`), and prior-return spillover HAC check (`beta = +0.0014, p = 0.8908`).
3. **Stationary Return-Scale Continuity (`Open_Return_Pct` vs `Prev_Close_Return_Pct`):** ADF stationarity (`-11.66, p = 1.93e-21`), Moving Block Bootstrap (`b=3`, `r = 0.9953`, 95% CI `[0.9923, 0.9971]`), Newey-West HAC OLS (`slope = 1.0002, HAC SE = 0.0064, t = 155.24`), and **3-month Block Permutation Test (`2,000` draws, `p = 0.0005`)**.
##### Why did you choose these statistical tests?
Standard level correlations spuriously inflate test statistics on non-stationary trending prices (`Close` ADF $p = 0.3291$). Transforming the close-to-open transition into **stationary opening gaps (`std = 1.24%` = just `0.56%` of monthly close-return variance)** and **stationary month-over-month return changes**, then evaluating significance with **Newey-West HAC + Moving Block Bootstrap + Block Permutation**, provides defensible time-series inference preserving 3-month serial structure.
"""))

    cells.append(md("""
### Hypothetical Statement - 2
#### 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.
- **$H_0$ (Null Hypothesis):** Mean monthly return (`Monthly_Return_Pct`) and log relative intra-month volatility (`ln(HL_Pct_Range)`) do not differ between Pre-Crisis (`Jul-05 to Aug-18`) and Post-Crisis (`Sep-18 to Nov-20`) periods.
- **$H_1$ (Alternate Hypothesis):** There is a statistically significant regime shift in monthly returns and log relative volatility after September 2018 (evaluated as **exploratory regime evidence**, not proof that a single event caused the entire difference).
#### 2. Perform an appropriate statistical test.
"""))
    cells.append(code("""
# Exploratory non-parametric Mann-Whitney U tests
pre_ret = df.loc[df["Post_Crisis_Flag"] == 0, "Monthly_Return_Pct"].dropna()
post_ret = df.loc[df["Post_Crisis_Flag"] == 1, "Monthly_Return_Pct"].dropna()
u_ret, p_ret = stats.mannwhitneyu(pre_ret, post_ret, alternative="two-sided")

pre_vol = df.loc[df["Post_Crisis_Flag"] == 0, "HL_Pct_Range"].dropna()
post_vol = df.loc[df["Post_Crisis_Flag"] == 1, "HL_Pct_Range"].dropna()
u_vol, p_vol = stats.mannwhitneyu(pre_vol, post_vol, alternative="two-sided")

# Time-series-aware Newey-West HAC OLS tests (maxlags=3 accounts for serial autocorrelation)
ret_sub = df[["Monthly_Return_Pct", "Post_Crisis_Flag"]].dropna()
hac_ret = sm.OLS(ret_sub["Monthly_Return_Pct"], sm.add_constant(ret_sub["Post_Crisis_Flag"])).fit(
    cov_type="HAC", cov_kwds={"maxlags": 3}
)
vol_sub = df[["HL_Pct_Range", "Post_Crisis_Flag"]].dropna()
hac_logvol = sm.OLS(np.log(vol_sub["HL_Pct_Range"]), sm.add_constant(vol_sub["Post_Crisis_Flag"])).fit(
    cov_type="HAC", cov_kwds={"maxlags": 3}
)

print(f"[Exploratory MWU] Monthly Return % -> Pre Med: {pre_ret.median():.2f}%, Post Med: {post_ret.median():.2f}% | U={u_ret:.1f}, p={p_ret:.4f}")
print(f"[Exploratory MWU] Relative Vol     -> Pre Mean: {pre_vol.mean():.3f}, Post Mean: {post_vol.mean():.3f} | U={u_vol:.1f}, p={p_vol:.3e}")
print(f"[Time-Series HAC] Return shift     -> coef={hac_ret.params['Post_Crisis_Flag']:.4f} pp/mo, HAC SE={hac_ret.bse['Post_Crisis_Flag']:.4f}, p={hac_ret.pvalues['Post_Crisis_Flag']:.4f}")
print(f"[Time-Series HAC] Log-Vol shift    -> coef={hac_logvol.params['Post_Crisis_Flag']:.4f}, HAC SE={hac_logvol.bse['Post_Crisis_Flag']:.4f}, p={hac_logvol.pvalues['Post_Crisis_Flag']:.3e}")
print("Decision:", "REJECT H0 under both HAC & exploratory tests (evidence of structural regime difference)" if (hac_ret.pvalues['Post_Crisis_Flag'] < 0.05 and hac_logvol.pvalues['Post_Crisis_Flag'] < 0.05) else "PARTIAL")
"""))
    cells.append(md("""
##### Which statistical test have you done to obtain P-Value?
1. **Time-Series-Aware Newey-West HAC OLS Regression** (`maxlags = 3`): tests regime mean shift while correcting standard errors for autocorrelation and heteroskedasticity (`Monthly_Return_Pct`: `coef = -10.49 pp/mo, p = 0.0118`; `ln(HL_Pct_Range)`: `coef = +0.8788, p = 7.97e-8`).
2. **Exploratory Mann-Whitney U Tests** (`p = 0.0058` on returns; `p = 1.35e-7` on relative volatility).
##### Why did you choose these tests & scope caveats?
Standard Mann-Whitney U assumes independent observations, which monthly financial time series can violate via autocorrelation. Pairing exploratory rank tests with **Newey-West HAC** inference validates the regime shift rigorously without assuming i.i.d. independence—while properly interpreting the result as **exploratory evidence of a structural regime difference** rather than causal proof that one single news event caused every subsequent move.
"""))

    cells.append(md("""
### Hypothetical Statement - 3
#### 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.
- **$H_0$ (Null Hypothesis):** The monthly `Close` price series has a unit root (is non-stationary).
- **$H_1$ (Alternate Hypothesis):** The series is stationary (tested on raw `Close` vs. log-returns $\\Delta \\ln(\\text{Close})$).
#### 2. Perform an appropriate statistical test.
"""))
    cells.append(code("""
adf_raw = adfuller(df["Close"].dropna(), result_object=True)
log_ret = np.log(df["Close"]).diff().dropna()
adf_lr = adfuller(log_ret, result_object=True)

print(f"Raw Close ADF      : stat={adf_raw.statistic:.4f}, p={adf_raw.pvalue:.4f} -> {'Stationary' if adf_raw.pvalue < 0.05 else 'Non-Stationary (Fail to Reject H0)'}")
print(f"Log-Return ADF     : stat={adf_lr.statistic:.4f}, p={adf_lr.pvalue:.3e} -> {'Stationary (Reject H0)' if adf_lr.pvalue < 0.05 else 'Non-Stationary'}")
"""))
    cells.append(md("""
##### Which statistical test have you done to obtain P-Value?
**Augmented Dickey-Fuller (ADF) unit-root test** on raw `Close` ($p = 0.3291$) and log-returns $\\Delta \\ln(\\text{Close})$ ($p = 1.286 \\times 10^{-21}$).
##### Why did you choose the specific statistical test?
The ADF test is the standard econometric test for stochastic trend / non-stationarity in time series. Confirming that raw `Close` is non-stationary while log-returns are stationary directly informs why pure ARIMA/lag models struggle on level shifts without differencing or contemporaneous anchors.
"""))

    # ------------------------------------------------------------------
    # 6. FEATURE ENGINEERING & DATA PRE-PROCESSING
    # ------------------------------------------------------------------
    cells.append(md("## ***6. Feature Engineering & Data Pre-processing***"))

    cells.append(md("### 1. Handling Missing Values"))
    cells.append(code("""
print("Missing values in raw OHLC dataset:", df_raw.isnull().sum().to_dict())
print("Leading NaNs from lagged/rolling features (dropped cleanly per track):", df[fsets["causal_lag_forecast"]].isnull().sum().to_dict())
"""))
    cells.append(md("""
#### What all missing value imputation techniques have you used and why did you use those techniques?
The raw dataset has **zero missing values** (`0` nulls across all 185 rows). Trailing lag/rolling features (`Prev_Close`, `MA_3`, `MA_12`) naturally produce leading `NaN`s for the first 1–12 months; rather than fabricating synthetic past prices prior to Yes Bank's July 2005 listing, we drop those leading warm-up rows cleanly inside `chronological_split()`.
"""))

    cells.append(md("### 2. Handling Outliers"))
    cells.append(code("""
q1, q3 = df["Close"].quantile([0.25, 0.75])
iqr = q3 - q1
upper_fence = q3 + 1.5 * iqr
outlier_rows = df[df["Close"] > upper_fence][["Date", "Open", "High", "Low", "Close"]]
print(f"IQR Upper Fence: INR {upper_fence:.2f} | Months above fence: {len(outlier_rows)}")
display(outlier_rows.head(10))
"""))
    cells.append(md("""
##### What all outlier treatment techniques have you used and why did you use those techniques?
The 12 months exceeding the IQR fence (`INR 333.08`) are **not** measurement noise—they represent Yes Bank's genuine 2017–2018 valuation peak immediately preceding the Rana Kapoor crisis. Winsorizing or dropping them would eliminate the exact peak-to-crash dynamics the model must evaluate. Instead, we preserve all rows and apply **L2/L1 regularization** and **Log-Log conditioning**.
"""))

    cells.append(md("### 3. Categorical Encoding"))
    cells.append(code("""
# Calendar month encoded cyclically (Month_Sin, Month_Cos) to preserve Dec->Jan continuity
display(df[["Date", "Month_Num", "Month_Sin", "Month_Cos"]].head(6))
"""))
    cells.append(md("""
#### What all categorical encoding techniques have you used & why did you use those techniques?
The raw dataset contains no nominal text categories; `Date` was parsed to `datetime64`, and calendar month was cyclically encoded via `sin`/`cos` (`Month_Sin`, `Month_Cos`) so December (`12`) and January (`1`) remain adjacent in feature space without arbitrary ordinal jumps. (Note: Textual NLP preprocessing is omitted because this dataset contains purely numerical OHLC time-series records.)
"""))

    cells.append(md("### 4. Feature Manipulation & Selection"))
    cells.append(code("""
print("Feature Sets Defined:")
for k, v in fsets.items():
    print(f"  - {k} ({len(v)} features): {v}")
"""))
    cells.append(md("""
##### What all feature selection methods have you used and why?
We combined **VIF multicollinearity diagnostics** (`compute_vif`), **Pearson/Spearman correlation analysis**, and **L1 Lasso regularization** across three structured feature tracks:
- **Track A (`ohlc_base`):** `Open`, `High`, `Low` (VIF 34.6–81.9, handled via Ridge/Lasso/ElasticNet).
- **Track B (`ohlc_decollinearized`):** `Mid_Price`, `HL_Range`, `Open_Position`, `Open_Gap`, `Return_Volatility_3M` (all VIF < 1.80!).
- **Track C (`causal_lag_forecast`):** 15 purely historical `t-1..t-12` features (including `Close_Level_Std_3M` and `Return_Volatility_3M`, zero current-month `Open/High/Low`) for genuine 1-month-ahead forecasting.
##### Which all features you found important and why?
`Low`, `High`, `Open`, and `Mid_Price` carry >97% explanatory power for contemporaneous intra-month `Close_t` estimation, while `Prev_Close` anchors 1-month-ahead forecasting.
"""))

    cells.append(md("### 5. Data Transformation & 6. Data Scaling"))
    cells.append(code("""
# Compare StandardScaler vs MinMaxScaler rigorously on chronological Ridge(alpha=0.1)
X_tr_demo, X_te_demo, y_tr_demo, y_te_demo, d_tr_demo, d_te_demo = chronological_split(df, fsets["ohlc_base"])
scaler_rows = []
for sname, sc in [("StandardScaler", StandardScaler()), ("MinMaxScaler", MinMaxScaler())]:
    p_sc = Pipeline([("scaler", sc), ("model", Ridge(alpha=0.1))]).fit(X_tr_demo, y_tr_demo)
    m_sc = compute_regression_metrics(y_te_demo, p_sc.predict(X_te_demo), X_tr_demo.shape[1])
    scaler_rows.append({"Scaler": sname, **m_sc})
scaler_cmp = pd.DataFrame(scaler_rows)
display(scaler_cmp)
"""))
    cells.append(md("""
#### Do you think that your data needs to be transformed & scaled? Explain Why?
- **Scaling (`StandardScaler` vs `MinMaxScaler`):** Fitted **exclusively on `X_train`** inside Scikit-Learn `Pipeline`s (zero test leakage). Empirically, `StandardScaler` achieves **Test RMSE INR 15.82 ($R^2=0.9848$, MAPE 12.26%)** vs. `MinMaxScaler` **RMSE INR 21.47 ($R^2=0.9719$, MAPE 15.56%)** on `Ridge(alpha=0.1)`. Why? Because `MinMaxScaler` compresses features into `[0, 1]`, magnifying the effective L2 penalty relative to standardized features and pulling out-of-range 2018 peak test prices (`>1.0` in MinMax space) downward!
- **Transformation (`Log-Log Conditioning`):** Because `Close` spans INR 9.98 to 367.90 with positive skew (+1.26), applying `np.log1p` to both `Open/High/Low` and `Close` (`TransformedTargetRegressor`) equalizes relative percentage error across price scales, dropping Test MAPE from **11.88% to 8.42%**.
"""))

    cells.append(md("### 7. Dimensionality Reduction"))
    cells.append(code("""
# Inspect PCA variance explained on Base OHLC (fitted strictly on training split)
pca_pipe = Pipeline([("scaler", StandardScaler()), ("pca", PCA())])
pca_pipe.fit(X_tr_demo)
exp_var = pca_pipe.named_steps["pca"].explained_variance_ratio_
print("PCA Explained Variance Ratio on Base OHLC (PC1, PC2, PC3):", np.round(exp_var, 5))
"""))
    cells.append(md("""
##### Do you think that dimensionality reduction is needed? Explain Why?
While PC1 captures **99.5%** of OHLC variance (confirming extreme collinearity), with only 3–14 predictors there is no curse of dimensionality. Retaining explicit financial features with **Ridge/Lasso** or **Decollinearized Track B** preserves direct INR interpretability rather than opaque PCA components.
"""))

    cells.append(md("### 8. Data Splitting & 9. Handling Imbalanced Dataset"))
    cells.append(code("""
print(f"Chronological 80/20 Split -> Train: {len(X_tr_demo)} rows ({d_tr_demo.min().strftime('%b-%y')} to {d_tr_demo.max().strftime('%b-%y')})")
print(f"                             Test : {len(X_te_demo)} rows ({d_te_demo.min().strftime('%b-%y')} to {d_te_demo.max().strftime('%b-%y')})")
print(f"Train Close range: INR {y_tr_demo.min():.2f} - {y_tr_demo.max():.2f}")
print(f"Test  Close range: INR {y_te_demo.min():.2f} - {y_te_demo.max():.2f}")
"""))
    cells.append(md("""
##### What data splitting ratio have you used and why? & Imbalanced Dataset Assessment
- **Chronological 80/20 Split (Zero Shuffling):** Random `train_test_split` on stock data causes severe look-ahead leakage. Our strict chronological split trains on **Jul-2005 to Oct-2017 (148 months)** and evaluates out-of-sample on **Nov-2017 to Nov-2020 (37 months)**—a rigorous stress test spanning both the **Aug-2018 peak (INR 404 High)** and the **2018–2020 crash (INR 11.95 Close)**.
- **Imbalance Note:** Class imbalance applies to classification targets, not continuous regression. Here, the natural regime imbalance (158 Pre-Crisis growth months vs. 27 Post-Crisis crash months) and right-skewed price scale are addressed via **Log-Log Target Conditioning** and **MAPE + RMSE dual evaluation**.
"""))

    # ------------------------------------------------------------------
    # 7. ML MODEL IMPLEMENTATION
    # ------------------------------------------------------------------
    cells.append(md("## ***7. ML Model Implementation***"))
    cells.append(md("""
We strictly distinguish **contemporaneous estimation** from **genuine ahead-of-month forecasting**, and **select champion models exclusively via `TimeSeriesSplit(n_splits=5)` `CV_RMSE` inside `X_train`** (zero test-set peeking!):
- **Track A — Contemporaneous OHLC Estimation (`Open_t, High_t, Low_t -> Close_t`):** Intra-month estimation only. Because `High_t` and `Low_t` are not known before month $t$ finishes, **Track A CANNOT predict next month's closing price ahead-of-time**.
- **Track B — Contemporaneous Decollinearized Estimation (`VIF < 1.80`):** Tests low-multicollinearity same-month + lagged features.
- **Track C — Genuine 1-Month-Ahead Causal Forecasting (`t-1..t-12 -> Close_t`):** Predicts `Close_t` **before month $t$ begins** using strictly historical OHLC lags, moving averages, return volatility, and calendar encodings—benchmarked under both **fixed-train CV selection** and **expanding-window walk-forward (rolling-origin) evaluation** against Naïve Persistence (`Close_{t-1}`) and Walk-Forward `ARIMA(1,1,1)`!
"""))

    cells.append(md("### Run Full Track A, Track B, and Track C Suites (CV-Selected + Walk-Forward Evaluation)"))
    cells.append(code("""
# Track A: Contemporaneous Estimation
X_tr_a, X_te_a, y_tr_a, y_te_a, d_tr_a, d_te_a = chronological_split(df, fsets["ohlc_base"])
res_a, models_a, preds_a = evaluate_model_suite(X_tr_a, X_te_a, y_tr_a, y_te_a)

# Track B: Contemporaneous Decollinearized Estimation
X_tr_b, X_te_b, y_tr_b, y_te_b, d_tr_b, d_te_b = chronological_split(df, fsets["ohlc_decollinearized"])
res_b, models_b, preds_b = evaluate_model_suite(X_tr_b, X_te_b, y_tr_b, y_te_b)

# Track C: Genuine 1-Month-Ahead Forecasting (Fixed-Train CV Selection + Expanding Walk-Forward)
X_tr_c, X_te_c, y_tr_c, y_te_c, d_tr_c, d_te_c = chronological_split(df, fsets["causal_lag_forecast"])
res_c, models_c, preds_c = evaluate_model_suite(
    X_tr_c, X_te_c, y_tr_c, y_te_c, include_return_models=True
)
tscv_c = TimeSeriesSplit(n_splits=5)
naive_cv_rmse = float(np.mean([
    np.sqrt(np.mean((y_tr_c.iloc[val] - X_tr_c["Prev_Close"].iloc[val]) ** 2))
    for _, val in tscv_c.split(X_tr_c)
]))
naive_metrics = compute_regression_metrics(y_te_c, X_te_c["Prev_Close"], n_features=1)

# Consistent Expanding-Window Walk-Forward Evaluation across all 35 test months (Jan-2018 - Nov-2020)
wf_df, wf_dates, wf_preds = walk_forward_track_c_evaluation(
    df, fsets["causal_lag_forecast"], train_ratio=0.80
)
arima_preds = wf_preds["WF_ARIMA(1,1,1)"]

print("=== TRACK A: CONTEMPORANEOUS ESTIMATION (SORTED BY CV_RMSE) ===")
display(res_a)
print("=== TRACK B: CONTEMPORANEOUS DECOLLINEARIZED ESTIMATION (SORTED BY CV_RMSE) ===")
display(res_b)
print("=== TRACK C: FIXED-TRAIN 1-MONTH-AHEAD FORECASTING (SORTED BY CV_RMSE) ===")
print(f"Naive Persistence (Close_{{t-1}} -> Close_t): CV_RMSE={naive_cv_rmse:.4f} | Test={naive_metrics}")
display(res_c)
xgb_base_c = res_c.loc[res_c["Model"] == "XGBoost_Baseline"].iloc[0]
print(
    f"CV-Selected vs Non-Selected Baselines -> Selected Return_XGBoost_Tuned: "
    f"CV_RMSE={res_c.iloc[0]['CV_RMSE']:.2f}, Test RMSE={res_c.iloc[0]['Test_RMSE']:.2f}, "
    f"Test MAE={res_c.iloc[0]['Test_MAE']:.2f}, Test MAPE={res_c.iloc[0]['Test_MAPE_Pct']:.2f}% | "
    f"Non-Selected XGBoost_Baseline: CV_RMSE={xgb_base_c['CV_RMSE']:.2f}, "
    f"Test RMSE={xgb_base_c['Test_RMSE']:.2f}, Test MAE={xgb_base_c['Test_MAE']:.2f}, "
    f"Test MAPE={xgb_base_c['Test_MAPE_Pct']:.2f}%"
)
print("=== TRACK C: EXPANDING WALK-FORWARD (ROLLING-ORIGIN) EVALUATION (35 TEST MONTHS) ===")
display(wf_df)
"""))

    cells.append(md("### ML Model - 1: Linear & Regularized Regression Family (Track A Estimation)"))
    cells.append(code("""
# Evaluation metric chart: CV_RMSE (selection metric) vs Test_MAPE_Pct (post-selection)
lin_models = ["Ridge_LogLog_Tuned", "LinearRegression_Baseline", "Ridge_Tuned", "Lasso_Tuned", "ElasticNet_Tuned"]
lin_df = res_a[res_a["Model"].isin(lin_models)].copy()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.barplot(data=lin_df, x="CV_RMSE", y="Model", palette="Blues_d", ax=axes[0])
axes[0].set_title("Model Family 1: TimeSeriesSplit CV RMSE (Selection Metric)")
axes[0].set_xlim(4.8, 5.7)

sns.barplot(data=lin_df, x="Test_MAPE_Pct", y="Model", palette="Greens_d", ax=axes[1])
axes[1].set_title("Model Family 1: Held-Out Test MAPE (%) - Log-Log Cuts Error by 29%!")
fig.tight_layout()
fig.savefig(FIG_DIR / "17_model1_linear_family_scores.png", bbox_inches="tight")
plt.show()

best_a_name = res_a.iloc[0]["Model"]
print(f"CV-Selected Track A Champion: {best_a_name} (CV_RMSE={res_a.iloc[0]['CV_RMSE']:.4f})")
print("Best Ridge alpha:", models_a["Ridge_Tuned"].named_steps["model"].alpha)
print("Best Lasso alpha:", models_a["Lasso_Tuned"].named_steps["model"].alpha)
"""))
    cells.append(md("""
#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.
- **CV-Selected Champion (`Ridge_LogLog_Tuned`):** Achieves the lowest `TimeSeriesSplit` **`CV_RMSE = 5.23`** on training folds (`2005–2017`). On the untouched held-out test set (`2017–2020`), it delivers **Test RMSE = INR 15.86**, **lowest Test MAE = INR 9.59**, **$R^2 = 0.9847$**, and **Test MAPE = 8.42%**.
- **OLS / Ridge / Lasso / ElasticNet (`Raw Scale`):** `Ridge_Tuned` (`CV_RMSE = 5.34`, Test RMSE **INR 15.82**, $R^2 = 0.9848$) delivers nearly identical rupee RMSE while `Ridge_LogLog_Tuned` cuts relative percentage error (**MAPE**) by **29% relatively** (`11.88% -> 8.42%`) across the INR 12-40 crash zone.
#### 2. Cross-Validation, Hyperparameter Tuning & Business Impact
- `GridSearchCV` over log-spaced `alpha` with **`TimeSeriesSplit(n_splits=5)`** ensures model choice never sees held-out test data. Lower MAPE ensures a ₹2 error at ₹15 (13%) is prevented just as carefully as a ₹20 error at ₹350.
"""))

    cells.append(md("### ML Model - 2: Random Forest Regressor (Bagging Ensemble)"))
    cells.append(code("""
rf_df = res_a[res_a["Model"].isin(["RandomForest_Baseline", "RandomForest_Tuned"])].copy()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
rf_melt = rf_df.melt(id_vars="Model", value_vars=["CV_RMSE", "Test_RMSE"], var_name="Split", value_name="RMSE")
sns.barplot(data=rf_melt, x="Model", y="RMSE", hue="Split", palette=["#4c72b0", "#dd8452"], ax=axes[0])
axes[0].set_title("Random Forest: CV RMSE vs Test RMSE (Extrapolation Gap)")

axes[1].plot(d_te_a, y_te_a, label="Actual Close", color="black", lw=2.2)
axes[1].plot(d_te_a, preds_a["RandomForest_Tuned"], label="RandomForest_Tuned", color="#e31a1c", ls="--", lw=1.8)
axes[1].plot(d_te_a, preds_a["Ridge_LogLog_Tuned"], label="Ridge_LogLog_Tuned", color="#1f78b4", ls="-.", lw=1.8)
axes[1].set_title("Held-Out Trajectory: Tree Ceiling vs Log-Log Linear Extrapolation")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "18_model2_random_forest.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.
Random Forest averages bootstrap decision trees. On Track A, `RandomForest_Baseline` (`CV_RMSE = 36.78`) and `RandomForest_Tuned` (`CV_RMSE = 36.70`) underperform regularized linear models by **7x on CV RMSE** (held-out Test RMSE **INR 21.61**, $R^2 = 0.9716$).
#### 2. Cross-Validation & Hyperparameter Tuning / Business Impact
`RandomizedSearchCV` (`TimeSeriesSplit(5)`) reduced training overfitting (`Train RMSE` `3.38 -> 4.09`), yet tree ensembles **cannot extrapolate beyond training target ceilings** (`INR 361.96`), disqualifying raw-level RF on Track A CV.
"""))

    cells.append(md("### ML Model - 3: Boosting Ensembles & Genuine 1-Month-Ahead Causal Forecasting (Track C)"))
    cells.append(code("""
boost_df = res_a[res_a["Model"].isin(["XGBoost_Baseline", "XGBoost_Tuned", "GradientBoosting_Tuned"])].copy()
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
b_melt = boost_df.melt(id_vars="Model", value_vars=["CV_RMSE", "Test_RMSE"], var_name="Split", value_name="RMSE")
sns.barplot(data=b_melt, x="Model", y="RMSE", hue="Split", palette=["#2ca02c", "#d62728"], ax=axes[0])
axes[0].set_title("Track A Boosting: CV RMSE vs Test RMSE")
axes[0].tick_params(axis="x", rotation=12)

# Track C Walk-Forward (Rolling-Origin) RMSE comparison across ARIMA, Persistence, & ML
sns.barplot(data=wf_df, x="WF_RMSE", y="Model", palette="viridis", ax=axes[1])
axes[1].axvline(naive_metrics["RMSE"], color="red", linestyle="--", lw=1.5, label=f"Naive Persistence ({naive_metrics['RMSE']:.2f})")
axes[1].set_title("Track C Walk-Forward RMSE: No Single Model Wins All Metrics")
axes[1].set_xlabel("Walk-Forward Test RMSE (INR)")
axes[1].legend(fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "19_model3_boosting_trackA_vs_trackC.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.
- On **Track A (Estimation Only)**, raw-level `GradientBoosting_Tuned` (`CV_RMSE = 36.06`, Test RMSE **INR 20.78**) and `XGBoost_Tuned` (`CV_RMSE = 37.49`, Test RMSE **INR 27.50**) fail CV selection due to monotonic trend clamping.
- On **Track C (Genuine 1-Month-Ahead Causal Forecasting)**:
  - **Fixed-Train `CV_RMSE` Selection:** Transforming the target into stationary log-returns (`LogReturnTargetRegressor`) lets **`Return_XGBoost_Tuned`** narrowly win training CV (**`CV_RMSE = 11.87`**, vs. `Return_Lasso_Tuned` **`11.95`**, Naive Persistence **`12.04`**, and `Lasso_Tuned` **`12.45`**), yielding held-out **Test RMSE = INR 41.35, MAE = INR 25.41, $R^2 = 0.8927$, MAPE = 24.03%**.
  - **Transparency on Non-Selected Baselines & Precise Benchmark Verdict:** On the fixed test split, **CV-selected `Return_XGBoost_Tuned` (`₹41.35`) did not beat Naïve Persistence (`₹39.35`, MAE `₹24.24`, MAPE `23.03%`)**. Looking at the full `res_c` table, non-selected **`XGBoost_Baseline`** achieved a lower held-out test RMSE (`₹37.95`) and MAE (`₹23.40`), **but its training `CV_RMSE` was severely unstable (`54.54`, worst in the suite) and its test MAPE was worse (`26.26%` vs Persistence `23.03%`)**, confirming why CV selection rightly avoided selecting it post-hoc on test performance.
  - **Expanding-Window Walk-Forward Trade-Offs (35 Test Months):** Under monthly walk-forward retraining, `WF_ARIMA(1,1,1)` achieves the best RMSE (`₹39.12`) and MAPE (`22.24%`), `Naive_Persistence` achieves the best MAE (`₹24.24`), and `WF_Level_XGBoost` achieves a marginally lower RMSE than persistence (`₹39.17` vs `₹39.35`) **but worse MAE (`₹25.75`) and worse MAPE (`28.23%`)**, while `WF_Return_XGBoost` (`₹40.76`) and `WF_Return_Ridge` (`₹40.55`) trail both. **Overall, no single model wins every metric and no ML approach demonstrated a consistent advantage across the walk-forward metrics.**
#### 2. Business Impact of Evaluation Metrics
- **CV_RMSE (Training Folds Only)** prevents selection bias even when non-selected baselines happen to score lower on one held-out metric (`XGBoost_Baseline` RMSE `₹37.95`), while **Expanding Walk-Forward** reveals honestly that pure price-lag ML offers no consistent edge over persistence/ARIMA during exogenous governance crises.
"""))

    cells.append(md("### Comprehensive Model Comparison & Final Selection"))
    cells.append(code("""
# Master comparison chart across Track A models (CV_RMSE + Held-Out Test MAPE)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.barplot(data=res_a, x="CV_RMSE", y="Model", palette="coolwarm", ax=axes[0])
axes[0].set_title("Track A Selection Metric: TimeSeriesSplit CV RMSE (INR)")

sns.barplot(data=res_a.sort_values("Test_MAPE_Pct"), x="Test_MAPE_Pct", y="Model", palette="mako", ax=axes[1])
axes[1].set_title("Track A Held-Out Test MAPE (%)")
fig.tight_layout()
fig.savefig(FIG_DIR / "20_all_models_comparison.png", bbox_inches="tight")
plt.show()

# Actual vs Predicted for CV-Selected Track A Estimator & Track C Forecaster
fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
axes[0].plot(d_te_a, y_te_a, label="Actual Close", color="#111111", lw=2.3, marker="o", ms=3.5)
axes[0].plot(d_te_a, preds_a["Ridge_LogLog_Tuned"], label="Ridge_LogLog_Tuned (Track A CV Winner)", color="#1b9e77", ls="--", lw=1.9)
axes[0].plot(d_te_a, preds_a["Ridge_Tuned"], label="Ridge_Tuned", color="#1f78b4", ls=":", lw=1.8)
axes[0].set_title("Track A Estimation: Held-Out Trajectory (Nov 2017 - Nov 2020)")
axes[0].set_ylabel("Close Price (INR)")
axes[0].legend(fontsize=8.5)

axes[1].plot(d_te_c, y_te_c, label="Actual Close", color="#111111", lw=2.3, marker="o", ms=3.5)
axes[1].plot(d_te_c, preds_c["Return_XGBoost_Tuned"], label="Return_XGBoost_Tuned (CV-Selected, Fixed)", color="#d95f02", ls="--", lw=1.9)
axes[1].plot(wf_dates, arima_preds, label="Walk-Forward ARIMA(1,1,1) (Stronger Benchmark)", color="#7570b3", ls=":", lw=1.8)
axes[1].set_title("Track C 1-Month-Ahead Forecast: Held-Out Trajectory (Jan 2018 - Nov 2020)")
axes[1].set_ylabel("Close Price (INR)")
axes[1].legend(fontsize=8.5)

fig.tight_layout()
fig.savefig(FIG_DIR / "21_final_actual_vs_predicted.png", bbox_inches="tight")
plt.show()

hero_fig = plot_naive_baseline_hero(
    res_c,
    wf_df,
    naive_metrics,
    save_path=FIG_DIR / "25_naive_baseline_vs_ml_hero.png",
)
plt.show()
"""))

    cells.append(md("### Residual Diagnostics & Moving Block Bootstrap 95% Confidence Intervals"))
    cells.append(code("""
# Residual diagnostics for CV-Selected Champions (Track A: Ridge_LogLog_Tuned, Track C: Return_XGBoost_Tuned)
res_loglog = y_te_a - preds_a["Ridge_LogLog_Tuned"]
res_ridge = y_te_a - preds_a["Ridge_Tuned"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].scatter(preds_a["Ridge_LogLog_Tuned"], res_loglog, alpha=0.85, color="#1b9e77", marker="^", label="Ridge_LogLog_Tuned (CV Winner)")
axes[0].scatter(preds_a["Ridge_Tuned"], res_ridge, alpha=0.7, color="#1f78b4", label="Ridge_Tuned")
axes[0].axhline(0, color="black", linestyle="--", lw=1.2)
axes[0].set_title("Track A Residuals vs Predicted Close (Held-Out Test)")
axes[0].set_xlabel("Predicted Close (INR)")
axes[0].set_ylabel("Residual: Actual - Predicted (INR)")
axes[0].legend()

sns.histplot(res_loglog, kde=True, color="#1b9e77", alpha=0.5, label="Ridge_LogLog_Tuned", ax=axes[1])
sns.histplot(res_ridge, kde=True, color="#1f78b4", alpha=0.4, label="Ridge_Tuned", ax=axes[1])
axes[1].axvline(0, color="black", linestyle="--")
axes[1].set_title("Track A Test Residual Distribution")
axes[1].set_xlabel("Residual (INR)")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "22_residual_diagnostics.png", bbox_inches="tight")
plt.show()

# Moving Block Bootstrap (block_size=3 months, 2000 resamples) preserving autocorrelation
for label, yt, yp in [
    ("Track A | Ridge_LogLog_Tuned (CV Winner)", y_te_a, preds_a["Ridge_LogLog_Tuned"]),
    ("Track A | Ridge_Tuned", y_te_a, preds_a["Ridge_Tuned"]),
    ("Track C | Return_XGBoost_Tuned (CV Winner)", y_te_c, preds_c["Return_XGBoost_Tuned"]),
]:
    cis = moving_block_bootstrap_ci(yt, yp, block_size=3, n_boot=2000, seed=42)
    print(f"{label:44s} | RMSE 95% CI: {cis['RMSE_95_CI']} | MAPE 95% CI: {cis['MAPE_95_CI']}%")
"""))

    cells.append(md("""
### 1. Which Evaluation metrics did you consider for a positive business impact and why?
- **`CV_RMSE` (`TimeSeriesSplit` inside `X_train`):** Ensures model selection is completely free of held-out test-set leakage.
- **Test `RMSE`, `MAE`, `MAPE`, and `Adjusted R²` (with Moving Block Bootstrap 95% CIs):** `RMSE` guards against severe rupee drawdowns, `MAPE` enforces percentage fairness across ₹360 peaks and ₹12 troughs, and `block_size=3` bootstrap CIs respect monthly residual autocorrelation.

### 2. Which ML models did you choose and what are the honest conclusions?
- **Contemporaneous Estimation Champion (Track A — `Ridge_LogLog_Tuned`):** Ranked #1 on strict `TimeSeriesSplit` CV (`CV_RMSE = 5.23`), delivering **Test RMSE = INR 15.86**, **lowest Test MAE = INR 9.59**, **$R^2 = 0.9847$**, and **Test MAPE = 8.42%** (Moving Block Bootstrap 95% CI `[5.54%, 12.11%]`). **Important:** Track A uses same-month `[Open_t, High_t, Low_t]` and is strictly an estimation model—it **cannot** forecast next month ahead-of-time.
- **Genuine 1-Month-Ahead Forecasting (Track C — Precise Benchmark Verdict):** `Return_XGBoost_Tuned` won strict training CV (`CV_RMSE = 11.87`), achieving held-out **Test RMSE = INR 41.35, MAE = INR 25.41, $R^2 = 0.8927$, MAPE = 24.03%**, so **the CV-selected return-target model did not beat Naïve Persistence (`RMSE ₹39.35`, `MAE ₹24.24`, `MAPE 23.03%`) on the fixed test set**. While non-selected `XGBoost_Baseline` scored lower fixed-test RMSE (`₹37.95`) and MAE (`₹23.40`), its training `CV_RMSE` was far worse (`54.54`) and its test MAPE was worse (`26.26%`). Similarly, in expanding walk-forward evaluation (`WF_ARIMA(1,1,1)` best RMSE `₹39.12` & MAPE `22.24%`; `Naive_Persistence` best MAE `₹24.24`; `WF_Level_XGBoost` RMSE `₹39.17` vs worse MAE `₹25.75` & MAPE `28.23%`), **no single model wins every metric and no ML approach demonstrated a consistent advantage across walk-forward metrics** without exogenous news/governance inputs.
"""))

    cells.append(md("### 3. Explain the model which you have used and the feature importance using any model explainability tool?"))
    cells.append(code("""
# Standardized coefficients, Permutation Importance, and SHAP Explainability for Ridge_Tuned
best_ridge = models_a["Ridge_Tuned"]
coefs = pd.Series(best_ridge.named_steps["model"].coef_, index=fsets["ohlc_base"]).sort_values(key=abs, ascending=False)
perm = permutation_importance(best_ridge, X_te_a, y_te_a, n_repeats=30, random_state=42, scoring="neg_root_mean_squared_error")
perm_df = pd.DataFrame({"Feature": fsets["ohlc_base"], "Perm_Importance_RMSE": perm.importances_mean}).sort_values("Perm_Importance_RMSE", ascending=False)

print("Standardized Ridge Coefficients (INR per 1-SD change):")
display(coefs.to_frame("Std_Coefficient"))
display(perm_df)

# SHAP LinearExplainer on scaled feature space
scaler_a = best_ridge.named_steps["scaler"]
X_tr_scaled = pd.DataFrame(scaler_a.transform(X_tr_a), columns=fsets["ohlc_base"])
X_te_scaled = pd.DataFrame(scaler_a.transform(X_te_a), columns=fsets["ohlc_base"])
explainer = shap.LinearExplainer(best_ridge.named_steps["model"], X_tr_scaled)
shap_values = explainer(X_te_scaled)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.barplot(x=coefs.values, y=coefs.index, palette="vlag", ax=axes[0])
axes[0].axvline(0, color="black", lw=1)
axes[0].set_title("Ridge Standardized Coefficients (Track A)")
axes[0].set_xlabel("Coefficient Weight (Standardized Inputs)")

mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
shap_bar = pd.DataFrame({"Feature": fsets["ohlc_base"], "Mean_Abs_SHAP": mean_abs_shap}).sort_values("Mean_Abs_SHAP", ascending=False)
sns.barplot(data=shap_bar, x="Mean_Abs_SHAP", y="Feature", palette="Blues_d", ax=axes[1])
axes[1].set_title("Mean |SHAP| Impact on Test Predictions (INR)")
fig.tight_layout()
fig.savefig(FIG_DIR / "23_explainability_coef_and_shap.png", bbox_inches="tight")
plt.show()

# SHAP Beeswarm Summary
plt.figure(figsize=(8, 4))
shap.summary_plot(shap_values, X_te_a, show=False)
plt.title("SHAP Summary Plot: Feature Impact on Yes Bank Monthly Close (INR)")
plt.tight_layout()
plt.savefig(FIG_DIR / "24_shap_summary_beeswarm.png", bbox_inches="tight")
plt.show()
"""))

    cells.append(md("""
#### Explainability Insights
- **`High` (`+73.69` INR/SD) and `Low` (`+63.39` INR/SD) carry strong positive weights, while `Open` (`-52.96` INR/SD) carries a compensatory negative weight:** Intuitively, `Close` sits within `[Low, High]`, and for a fixed `[Low, High]` envelope, a *higher* `Open` implies intra-month selling pressure (bearish candle), nudging predicted `Close` closer to `Low`, whereas a *lower* `Open` near `Low` implies a bullish rally toward `High`.
- **Permutation Importance** confirms the exact ranking on the test set: **`High` (`142.82` RMSE impact)** > **`Low` (`120.51`)** > **`Open` (`100.36`)**, mirrored closely by Mean |SHAP| attributions.
"""))

    # ------------------------------------------------------------------
    # 8. FUTURE WORK & REPRODUCIBLE INFERENCE SANITY CHECK
    # ------------------------------------------------------------------
    cells.append(md("## ***8. Future Work (Model Persistence & Reproducible Inference Sanity Check)***"))
    cells.append(md("### 1. Save CV-selected estimation (Track A) and 1-month-ahead forecasting (Track C) artifacts via joblib."))
    cells.append(code("""
best_a_name = res_a.iloc[0]["Model"]
best_c_name = res_c.iloc[0]["Model"]

best_loglog_path = save_model_artifact(
    models_a[best_a_name],
    MODEL_DIR / "best_yes_bank_loglog_model.joblib",
    metadata={
        "task_type": "contemporaneous_ohlc_estimation",
        "model_name": best_a_name,
        "features": fsets["ohlc_base"],
        "metrics": res_a.iloc[0].to_dict(),
    },
)
best_ridge_path = save_model_artifact(
    models_a["Ridge_Tuned"],
    MODEL_DIR / "best_yes_bank_ohlc_model.joblib",
    metadata={
        "task_type": "contemporaneous_ohlc_estimation",
        "model_name": "Ridge_Tuned",
        "features": fsets["ohlc_base"],
        "metrics": res_a.loc[res_a["Model"] == "Ridge_Tuned"].iloc[0].to_dict(),
    },
)
best_forecast_path = save_model_artifact(
    models_c[best_c_name],
    MODEL_DIR / "best_yes_bank_forecast_model.joblib",
    metadata={
        "task_type": "causal_1m_ahead_forecast",
        "model_name": best_c_name,
        "features": fsets["causal_lag_forecast"],
        "metrics": res_c.iloc[0].to_dict(),
    },
)
print("Saved Track A Champion  ->", best_loglog_path)
print("Saved Track A Companion ->", best_ridge_path)
print("Saved Track C Forecaster->", best_forecast_path)
"""))

    cells.append(md("### 2. Saved-Model Reload Sanity Check on Held-Out Test Examples (Track A & Track C)."))
    cells.append(code("""
# Reload both Track A estimation and Track C 1-month-ahead forecasting bundles
reloaded_est = load_model_artifact(best_loglog_path)
reloaded_fc = load_model_artifact(best_forecast_path)

# Track A held-out test reload check (last 5 held-out test months)
sample_heldout = X_te_a.tail(5)
sample_actual = y_te_a.tail(5)
sample_dates = d_te_a.tail(5).dt.strftime("%b-%Y")
sample_preds = reloaded_est["model"].predict(sample_heldout)

sanity_df = pd.DataFrame({
    "Month": sample_dates.values,
    "Open": sample_heldout["Open"].values,
    "High": sample_heldout["High"].values,
    "Low": sample_heldout["Low"].values,
    "Actual_Close": sample_actual.values,
    "TrackA_Est_Close": np.round(sample_preds, 2),
    "Abs_Error_INR": np.round(np.abs(sample_actual.values - sample_preds), 2),
})
display(sanity_df)
assert np.all(np.isfinite(sample_preds)), "Track A sanity check failed!"

# Track C genuine 1-month-ahead forecast reload check (Nov-2020 held-out test & Dec-2020 forward)
fc_nov20 = forecast_next_month_close(reloaded_fc, df_raw.iloc[:-1])
fc_dec20 = forecast_next_month_close(reloaded_fc, df_raw)
print(f"Track C Held-Out Nov-2020 Forecast (using data <= Oct-2020): {fc_nov20} | Actual Close: {df_raw['Close'].iloc[-1]:.2f}")
print(f"Track C Forward  Dec-2020 Forecast (using data <= Nov-2020): {fc_dec20}")
assert np.isfinite(fc_nov20["predicted_close"]) and np.isfinite(fc_dec20["predicted_close"])
print("Track A & Track C saved-model reload sanity checks PASSED.")
"""))

    cells.append(md("""
### ***Both Estimation & Forecasting Pipelines Are Validated, Saved for Reproducible Inference, and Live in [app.py](https://yes-bank.streamlit.app/) (`streamlit run app.py`).***
"""))

    cells.append(md("""
# **Conclusion & Practical Business Recommendations**

### Key Takeaways
1. **Strict CV-Selected Contemporaneous Estimation (Track A — Estimation Only):** `Ridge_LogLog_Tuned` ranks #1 on `TimeSeriesSplit` CV (`CV_RMSE = 5.23`) and achieves **Test RMSE = INR 15.86, Test MAE = INR 9.59, $R^2 = 0.9847$, and MAPE = 8.42%** (Moving Block Bootstrap 95% CI: `[5.54%, 12.11%]`). Because Track A uses same-month `High_t` and `Low_t`, it **cannot** forecast future months ahead-of-time.
2. **Multicollinearity Resolved (Track B):** Transforming raw OHLC (`VIF` 34.56–81.93) into `Mid_Price`, `HL_Range`, `Open_Position`, `Open_Gap`, and `Return_Volatility_3M` cuts every `VIF` below **1.80** while CV-selected `Lasso_Tuned` retains $R^2 = 0.9736$.
3. **Genuine 1-Month-Ahead Causal Forecasting (Track C — Precise Benchmark Finding):** The CV-selected `Return_XGBoost_Tuned` (`CV_RMSE = 11.87`, held-out `Test RMSE = INR 41.35`, `MAE = INR 25.41`, `MAPE = 24.03%`) **did not beat Naïve Persistence (`INR 39.35`, `MAE 24.24`, `MAPE 23.03%`) on the fixed test set**. Non-selected `XGBoost_Baseline` scored lower test RMSE (`INR 37.95`) and MAE (`INR 23.40`) only alongside much worse training `CV_RMSE = 54.54` and worse test `MAPE = 26.26%`. Across expanding walk-forward evaluation (`WF_ARIMA(1,1,1)` `₹39.12` RMSE / `22.24%` MAPE; `Naive_Persistence` `₹24.24` MAE; `WF_Level_XGBoost` `₹39.17` RMSE / `25.75` MAE / `28.23%` MAPE), **no ML approach demonstrated a consistent advantage across all walk-forward metrics** across exogenous fraud shocks.

### Proposed Operational Recommendations (Research Prototype)
> *Note: This repository is a research prototype for educational and evaluation purposes, not a live financial service. The illustrative monitoring thresholds below are **proposed starting points requiring out-of-sample backtesting and risk-committee calibration** before deployment—not experimentally validated rules.*

- **Use Track A Strictly for Post-Close / Intra-Month Fair-Value Diagnostics:** Keep Track C (`best_yes_bank_forecast_model.joblib`) separate as the ahead-of-month ML research artifact alongside **Naïve Persistence and `ARIMA(1,1,1)` as required baseline benchmarks** (since they outperformed ML on held-out forecasting).
- **Proposed Heuristic Volatility Monitoring (Requires Calibration):** At month start, monitor lagged `Prev_HL_Pct_Range`, `Return_Volatility_3M`, and `Close_Level_Std_3M` (`<= t-1`); intra-month, track live running `(High_so_far - Low_so_far) / Low_so_far`, calibrating an alert threshold (e.g., an illustrative starting value of `0.50`) on validation regimes before operational use.
- **Governance Integration & Recalibration Alerts:** Supplement price history with RBI regulatory filings and news NLP sentiment; monitor rolling 3-month MAPE against a calibrated drift threshold (e.g., an illustrative `15%` starting point pending backtesting).

### ***Hurrah! You have successfully completed your Machine Learning Capstone Project !!!***
"""))

    nb.cells = cells
    return nb


if __name__ == "__main__":
    nb = build_notebook()
    out_path = Path("Yes_Bank_Stock_Closing_Price_Prediction.ipynb")
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote notebook with {len(nb.cells)} cells to {out_path.resolve()}")
