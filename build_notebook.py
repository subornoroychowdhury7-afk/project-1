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

This project builds an end-to-end, production-grade regression and forecasting pipeline on **185 continuous monthly records (`Jul-2005` to `Nov-2020`)** to predict Yes Bank's monthly closing stock price (`Close`) and evaluate how linear, regularized, target-conditioned, and tree-based ensemble models perform across structural market regimes.

Following the project architecture, the workflow progresses through six disciplined stages:
1. **Exploratory Data Analysis (UBM Rule - Univariate, Bivariate, Multivariate):** Sixteen visualizations covering monthly candlestick structure, 3M/6M/12M moving averages, return distributions, crisis regime shifts, `Close(n)` vs `Open(n+1)` continuity, correlation heatmaps, pair plots, and Variance Inflation Factor (VIF) multicollinearity diagnostics.
2. **Data Clean-up & Integrity Audit:** Programmatic verification confirming **0 missing values**, **0 duplicate rows/dates**, **0 non-positive prices**, **0 OHLC boundary violations**, and **0 missing monthly intervals**. We also document a minor data-dictionary typo in the reference brief (which mislabeled `Close` and daily vs. monthly granularity).
3. **Statistical Hypothesis Testing:** Formal validation of three hypotheses: (H1) near-perfect continuity between prior month `Close(n)` and next month `Open(n+1)` ($r = 0.99995, p < 10^{-100}$); (H2) significant post-September 2018 regime shift in monthly returns (median `+2.85%` pre-crisis vs `-8.49%` post-crisis, Mann-Whitney $p = 0.0058$) and a >4x jump in relative intra-month volatility ($p = 1.35 \\times 10^{-7}$); and (H3) non-stationarity of raw `Close` (ADF $p = 0.3291$) resolved by log-differencing (ADF $p = 1.29 \\times 10^{-21}$).
4. **Feature Engineering & Pre-processing:** Strictly causal lag/rolling indicators (`Prev_Close`, `MA_3`, `MA_6`, `MA_12`, `Volatility_3M`, `Open_Gap`), decollinearized OHLC transforms (`Mid_Price`, `HL_Range`, `Open_Position`) reducing max VIF from **81.93** to **2.14**, chronological **80/20 train-test splitting** (`Jul-05 to Oct-17` train vs `Nov-17 to Nov-20` test covering the full 2018 crash), and leakage-free `StandardScaler` + `log1p` target-feature conditioning inside Scikit-Learn `Pipeline`s.
5. **Multi-Track Modeling & Hyperparameter Tuning:** Systematic benchmarking with `TimeSeriesSplit` cross-validation across Linear, Ridge, Lasso, ElasticNet, Log-Log Ridge, Random Forest, Gradient Boosting, and XGBoost on three experimental tracks: **Track A (Base OHLC)**, **Track B (Decollinearized Features)**, and **Track C (Purely Causal 1-Month-Ahead Forecasting without current-month Open/High/Low)**.
6. **Explainability & Deployment Readiness:** SHAP and standardized-coefficient interpretability, residual diagnostics, bootstrap 95% confidence intervals, `joblib` serialization, and unseen-data reload verification.

**Headline Results:** On Track A, **`Ridge_Tuned`** achieves **Test RMSE = INR 15.82**, **MAE = INR 9.78**, **$R^2 = 0.9848$**, and **`Ridge_LogLog_Tuned`** reduces percentage error (**MAPE**) by **29% relatively** from **11.88% down to 8.42%** (**MAE = INR 9.59**, **$R^2 = 0.9847$**). Crucially, tree ensembles underperform linear regularized models on Track A (`XGBoost_Tuned` RMSE = INR 27.47) due to inability to extrapolate smoothly above training price ceilings and overfitting. On purely causal 1-month-ahead forecasting (Track C), `XGBoost_Baseline` (`RMSE INR 37.12`, $R^2 = 0.9136$) and `XGBoost_Tuned` (`RMSE INR 37.85`, $R^2 = 0.9101$) beat both Rolling `ARIMA(1,1,1)` (**INR 39.12**) and naive persistence (**INR 39.35**), proving that while historical lags capture momentum, sudden governance shocks require external news/fundamental signals.
"""))

    cells.append(md("""
# **GitHub Link -**
https://github.com/subornoroychowdhury7-afk/project-1
"""))

    cells.append(md("""
# **Problem Statement**

Yes Bank has been in the spotlight since 2018 due to the fraud and governance crisis involving co-founder Rana Kapoor, triggering severe structural volatility and valuation erosion. Using monthly OHLC stock price data (`Date`, `Open`, `High`, `Low`, `Close`) from July 2005 to November 2020, the objective is to build, validate, tune, and explain machine learning regression models capable of accurately predicting Yes Bank's monthly closing price, while rigorously assessing whether historical price-based models can handle sudden corporate-governance regime shocks.

#### **Define Your Business Objective?**

1. **Accurate Closing Price Estimation & Fair-Value Benchmarking:** Provide institutional risk desks, portfolio managers, and retail analysts with a calibrated, low-error regression model (`R2 > 0.98`, low MAPE across price scales) to estimate monthly closing prices from intra-month trading bounds and historical momentum.
2. **Regime & Tail-Risk Awareness:** Quantify how the September 2018 Rana Kapoor crisis and March 2020 RBI moratorium altered return distributions and relative volatility, establishing why pure price-lag time-series models must be paired with governance/event-risk alerts.
3. **Production & MLOps Reliability:** Deliver leakage-free, modular, reproducible pipelines saved as deployable artifacts with clear model explainability (SHAP & coefficient attribution).
"""))

    cells.append(md("""
# **General Guidelines Followed**
- **Modular & Production-Grade Code:** Reusable data loading, feature engineering, modeling, and plotting logic resides in `src/` with exception handling, docstrings, and zero target leakage.
- **Strict Chronological Discipline:** No random train-test shuffling; `TimeSeriesSplit(n_splits=5)` is used for all hyperparameter searches, and scalers/transformers are fitted strictly on training folds.
- **UBM Visualization Standard:** Every chart explicitly answers *Why picked*, *Insights*, and *Business Impact*.
"""))

    cells.append(md("# ***Let's Begin !***"))
    cells.append(md("## ***1. Know Your Data***"))
    cells.append(md("### Import Libraries"))

    cells.append(code("""
# Google Colab & environment portability bootstrap (instant no-op when running locally)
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

if importlib.util.find_spec("shap") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "shap"])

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
    evaluate_model_suite,
    load_model_artifact,
    save_model_artifact,
)
from src.visualization import (
    plot_actual_vs_predicted,
    plot_monthly_candlestick,
    plot_moving_averages,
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
# Load dataset via modular data loader with schema & OHLC integrity validation
DATA_PATH = Path("data/data_YesBank_StockPrices.csv")
try:
    df_raw, data_audit = load_yesbank_data(DATA_PATH)
    print("Dataset loaded and validated successfully.")
except Exception as exc:
    logging.error("Data loading failed: %s", exc)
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
# Engineer strictly causal, non-leaky domain, lag, volatility, and regime features
df = engineer_features(df_raw)
print(f"Engineered dataset shape: {df.shape}")
display(df[["Date", "Open", "High", "Low", "Close", "HL_Range", "Mid_Price", "Prev_Close", "MA_3", "Open_Gap", "Monthly_Return_Pct", "Regime"]].head(10))
"""))

    cells.append(md("""
### What all manipulations have you done and insights you found?
1. **Chronological Parsing & Sorting:** Converted `Jul-05` string dates to `datetime64` (`%b-%y`) and verified strict monotonic monthly ordering with zero gaps.
2. **Intra-Month Structural Features (Zero Target Leakage):** Computed `HL_Range` (`High - Low`), `HL_Pct_Range` (`(High - Low)/Low`), `Mid_Price` (`(High + Low)/2`), `Open_High_Diff`, `Open_Low_Diff`, and `Open_Position` (`(Open - Low)/HL_Range`). None of these use `Close_t`.
3. **Strictly Causal Lag & Rolling Indicators:** Shifted all historical `Close` features by at least 1 month (`Prev_Close`, `Close_Lag2`, `Close_Lag3`, `MA_3`, `MA_6`, `MA_12`, `Volatility_3M`, `Prev_Return_Pct`, `Open_Gap = Open_t - Close_{t-1}`) so zero future or target information leaks into predictors.
4. **Regime Labeling:** Marked **September 2018** (`2018-09-01`) as the structural break separating the **Pre-Crisis** growth era (`158` months) from the **Post-Crisis** governance shock era (`27` months).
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
    cells.append(md("#### Chart - 8: Is `Close(n)` Correlated to `Open(n+1)`? (Bivariate Architecture Question)"))
    cells.append(code("""
h1_df = df[["Prev_Close", "Open", "Regime"]].dropna()
r_val, p_val = stats.pearsonr(h1_df["Prev_Close"], h1_df["Open"])

fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(data=h1_df, x="Prev_Close", y="Open", hue="Regime", palette=["#1f78b4", "#e31a1c"], alpha=0.8, s=55, ax=ax)
lims = [0, 390]
ax.plot(lims, lims, "k--", lw=1.3, label="Identity Line (Open_{n+1} = Close_n)")
ax.set_title(f"Chart 8: Prior Month Close(n) vs Current Month Open(n+1) (r = {r_val:.5f})")
ax.set_xlabel("Previous Month Close Price: Close(n) [INR]")
ax.set_ylabel("Current Month Open Price: Open(n+1) [INR]")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "08_prev_close_vs_next_open.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Directly answers the Project Architecture prompt: *"Is Closing price of the nth day [month] correlated to the opening price of n+1th day [month]?"*
##### 2. What is/are the insight(s) found from the chart?
- Points lie almost identically along the $y=x$ diagonal with **Pearson $r = 0.99995$** across both Pre-Crisis and Post-Crisis regimes!
##### 3. Will the gained insights help creating a positive business impact?
Yes. Knowing `Open_{t}` at the very start of month *t* effectively captures `Close_{t-1}` (`Open_Gap` averages near zero with occasional news gaps), making `Open_t` a clean, high-signal anchor at month start.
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
    cells.append(md("#### Chart - 12: Intra-Month Volatility (`HL_Range`) vs Trailing 3-Month Volatility"))
    cells.append(code("""
fig, ax1 = plt.subplots(figsize=(14, 4.8))
ax1.plot(df["Date"], df["HL_Range"], color="#d95f02", lw=1.8, label="Intra-Month High-Low Range (INR)")
ax1.plot(df["Date"], df["Volatility_3M"], color="#7570b3", lw=1.8, linestyle="--", label="Trailing 3M Close Std Dev (INR)")
ax1.axvline(pd.Timestamp("2018-09-01"), color="#b2182b", linestyle=":", lw=1.5, label="Sep 2018 Fraud Disclosure")
ax1.set_title("Chart 12: Volatility Clustering — Intra-Month Range & Trailing 3M Std Dev")
ax1.set_xlabel("Date")
ax1.set_ylabel("Volatility (INR)")
ax1.legend(loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "12_volatility_clustering.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
##### 1. Why did you pick the specific chart?
Visualizes how price uncertainty evolves chronologically and verifies whether trailing 3-month volatility tracks intra-month trading turbulence.
##### 2. What is/are the insight(s) found from the chart?
- Volatility spikes sharply during **2013**, **2016–2017** (high absolute price base), and peaks violently at **INR 183.85** in **Sep 2018** before remaining elevated relative to price through 2020.
##### 3. Will the gained insights help creating a positive business impact?
Yes. Trailing volatility (`Volatility_3M`) acts as a leading uncertainty indicator for dynamic confidence intervals around point predictions.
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
corr_cols = ["Open", "High", "Low", "Close", "Mid_Price", "HL_Range", "Open_Position", "Prev_Close", "MA_3", "Open_Gap", "Volatility_3M"]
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
axes[1].set_title("Decollinearized Features (All VIF < 2.15)")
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
- Transforming them into `Mid_Price`, `HL_Range`, `Open_Position`, `Open_Gap`, and `Volatility_3M` slashes **every VIF below 2.15**!
##### 3. Will the gained insights help creating a positive business impact?
Yes. Gives stakeholders two clean choices: keep interpretable low-VIF drivers (`Track B`, VIF < 2.15) for causal attribution, or use **L2 Ridge / L1 Lasso** on `Open, High, Low` (`Track A`) when minimizing raw RMSE is top priority.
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
ax.axvline(0.5, color="#6a3d9a", linestyle=":", lw=1.4, label="High-Volatility Threshold (HL_Pct_Range = 0.50)")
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
- Pre-Crisis months cluster tightly inside `HL_Pct_Range < 0.50` with balanced positive returns.
- Post-Crisis observations spread violently past `HL_Pct_Range > 0.50` (reaching `14.8x` in Mar 2020 with `-36.2%` candle body drop).
##### 3. Will the gained insights help creating a positive business impact?
Yes. Establishes `HL_Pct_Range > 0.50` as an empirical **volatility regime trigger** for automated trading-desk risk alerts.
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
- **$H_0$ (Null Hypothesis):** There is no linear or monotonic correlation between month *n*'s closing price `Close(n)` and month *n+1*'s opening price `Open(n+1)` ($\\rho = 0$).
- **$H_1$ (Alternate Hypothesis):** There is a statistically significant correlation between `Close(n)` and `Open(n+1)` ($\\rho \\neq 0$).
#### 2. Perform an appropriate statistical test.
"""))
    cells.append(code("""
h1_df = df[["Prev_Close", "Open"]].dropna()
r_h1, p_h1_pearson = stats.pearsonr(h1_df["Prev_Close"], h1_df["Open"])
rho_h1, p_h1_spearman = stats.spearmanr(h1_df["Prev_Close"], h1_df["Open"])
print(f"Pearson r   = {r_h1:.6f}, p-value = {p_h1_pearson:.3e}")
print(f"Spearman rho= {rho_h1:.6f}, p-value = {p_h1_spearman:.3e}")
print("Decision:", "REJECT H0 (Significant correlation)" if p_h1_pearson < 0.05 else "FAIL TO REJECT H0")
"""))
    cells.append(md("""
##### Which statistical test have you done to obtain P-Value?
Both **Pearson's correlation test** (parametric linear correlation) and **Spearman's rank correlation test** (non-parametric monotonic correlation, robust to skewness).
##### Why did you choose the specific statistical test?
Because stock prices are right-skewed (`skew = 1.26`), pairing Pearson $r$ with rank-based Spearman $\\rho$ ensures the conclusion ($r = 0.999949, \\rho = 0.999812, p \\approx 0$) holds without relying on normality assumptions. We strongly **reject $H_0$**.
"""))

    cells.append(md("""
### Hypothetical Statement - 2
#### 1. State Your research hypothesis as a null hypothesis and alternate hypothesis.
- **$H_0$ (Null Hypothesis):** The September 2018 Rana Kapoor governance crisis did **not** change the distribution of Yes Bank's monthly returns (`Monthly_Return_Pct`) or relative intra-month volatility (`HL_Pct_Range`).
- **$H_1$ (Alternate Hypothesis):** Monthly returns and relative intra-month volatility differ significantly between Pre-Crisis (`Jul-05 to Aug-18`) and Post-Crisis (`Sep-18 to Nov-20`) regimes.
#### 2. Perform an appropriate statistical test.
"""))
    cells.append(code("""
pre_ret = df.loc[df["Post_Crisis_Flag"] == 0, "Monthly_Return_Pct"].dropna()
post_ret = df.loc[df["Post_Crisis_Flag"] == 1, "Monthly_Return_Pct"].dropna()
u_ret, p_ret = stats.mannwhitneyu(pre_ret, post_ret, alternative="two-sided")

pre_vol = df.loc[df["Post_Crisis_Flag"] == 0, "HL_Pct_Range"].dropna()
post_vol = df.loc[df["Post_Crisis_Flag"] == 1, "HL_Pct_Range"].dropna()
u_vol, p_vol = stats.mannwhitneyu(pre_vol, post_vol, alternative="two-sided")

print(f"Monthly Return %  -> Pre Median: {pre_ret.median():.2f}%, Post Median: {post_ret.median():.2f}% | Mann-Whitney U={u_ret:.1f}, p={p_ret:.4f}")
print(f"Relative Vol      -> Pre Mean:   {pre_vol.mean():.3f}, Post Mean:   {post_vol.mean():.3f} | Mann-Whitney U={u_vol:.1f}, p={p_vol:.3e}")
print("Decision:", "REJECT H0 (Significant regime shift in returns & volatility)" if (p_ret < 0.05 and p_vol < 0.05) else "PARTIAL/FAIL")
"""))
    cells.append(md("""
##### Which statistical test have you done to obtain P-Value?
**Two-sided Mann-Whitney U test** on both `Monthly_Return_Pct` ($p = 0.0058$) and `HL_Pct_Range` ($p = 1.354 \\times 10^{-7}$).
##### Why did you choose the specific statistical test?
Financial returns and volatility ratios exhibit fat tails and unequal sample sizes (157/158 Pre-Crisis vs 27 Post-Crisis months), making the non-parametric Mann-Whitney U test strictly more reliable than an equal-variance t-test. We **reject $H_0$** for both returns and relative volatility!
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
- **Track B (`ohlc_decollinearized`):** `Mid_Price`, `HL_Range`, `Open_Position`, `Open_Gap`, `Volatility_3M` (all VIF < 2.15!).
- **Track C (`causal_lag_forecast`):** 14 purely historical `t-1..t-12` features (zero contemporaneous month `Open/High/Low`) for true 1-month-ahead forecasting.
##### Which all features you found important and why?
`Low`, `High`, `Open`, and `Mid_Price` carry >97% explanatory power for same-month `Close`, while `Prev_Close`, `MA_3`, `MA_6`, `Prev_High`, and `Prev_Low` anchor 1-month-ahead forecasting.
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
We evaluate all candidate models systematically across our three experimental tracks using identical chronological splits and **`TimeSeriesSplit(n_splits=5)`** cross-validation:
- **Track A (`Base OHLC: Open, High, Low -> Close`):** Benchmark intra-month closing price estimation.
- **Track B (`Decollinearized OHLC + Causal Lags -> Close`):** Low-multicollinearity (`VIF < 2.15`) feature set.
- **Track C (`Purely Causal 1-Month-Ahead Forecasting`):** Predicting `Close_t` using **only `t-1` and earlier history** (answering whether time-series/lag models can handle sudden corporate fraud crashes).
"""))

    cells.append(md("### Run Full Track A, Track B, and Track C Model Suites"))
    cells.append(code("""
# Track A
X_tr_a, X_te_a, y_tr_a, y_te_a, d_tr_a, d_te_a = chronological_split(df, fsets["ohlc_base"])
res_a, models_a, preds_a = evaluate_model_suite(X_tr_a, X_te_a, y_tr_a, y_te_a)

# Track B
X_tr_b, X_te_b, y_tr_b, y_te_b, d_tr_b, d_te_b = chronological_split(df, fsets["ohlc_decollinearized"])
res_b, models_b, preds_b = evaluate_model_suite(X_tr_b, X_te_b, y_tr_b, y_te_b)

# Track C (with Naive Persistence & Classical Rolling ARIMA(1,1,1) Time-Series Benchmark)
X_tr_c, X_te_c, y_tr_c, y_te_c, d_tr_c, d_te_c = chronological_split(df, fsets["causal_lag_forecast"])
res_c, models_c, preds_c = evaluate_model_suite(X_tr_c, X_te_c, y_tr_c, y_te_c)
naive_metrics = compute_regression_metrics(y_te_c, X_te_c["Prev_Close"], n_features=1)

# Classical Rolling 1-Step-Ahead ARIMA(1,1,1) on exact Track C Test dates
test_start_c = d_te_c.min()
full_close_series = df.set_index("Date")["Close"]
history_arima = list(full_close_series[full_close_series.index < test_start_c].values)
test_series_c = full_close_series[full_close_series.index >= test_start_c]
arima_preds = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for obs in test_series_c.values:
        fit_arima = ARIMA(history_arima, order=(1, 1, 1)).fit()
        arima_preds.append(float(fit_arima.forecast(steps=1)[0]))
        history_arima.append(float(obs))
arima_preds = np.array(arima_preds)
arima_metrics = compute_regression_metrics(test_series_c.values, arima_preds, n_features=2)

print("=== TRACK A: BASE OHLC RESULTS ===")
display(res_a)
print("=== TRACK B: DECOLLINEARIZED RESULTS ===")
display(res_b)
print("=== TRACK C: PURELY CAUSAL 1-MONTH-AHEAD FORECASTING RESULTS ===")
print("Naive Persistence (Close_{t-1} -> Close_t):", naive_metrics)
print("Rolling 1-Step ARIMA(1,1,1)              :", arima_metrics)
display(res_c)
"""))

    cells.append(md("### ML Model - 1: Linear & Regularized Regression Family (OLS, Ridge, Lasso, ElasticNet, Log-Log Ridge)"))
    cells.append(code("""
# Evaluation metric chart for Linear & Regularized family (Track A)
lin_models = ["LinearRegression_Baseline", "Ridge_Tuned", "Lasso_Tuned", "ElasticNet_Tuned", "Ridge_LogLog_Tuned"]
lin_df = res_a[res_a["Model"].isin(lin_models)].copy()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.barplot(data=lin_df, x="Test_RMSE", y="Model", palette="Blues_d", ax=axes[0])
axes[0].set_title("ML Model Family 1: Test RMSE (INR) - Lower is Better")
axes[0].set_xlim(15.0, 16.5)

sns.barplot(data=lin_df, x="Test_MAPE_Pct", y="Model", palette="Teal_d" if False else "Greens_d", ax=axes[1])
axes[1].set_title("ML Model Family 1: Test MAPE (%) - Log-Log Cuts Error by 29%!")
fig.tight_layout()
fig.savefig(FIG_DIR / "17_model1_linear_family_scores.png", bbox_inches="tight")
plt.show()

# Print tuned Ridge alpha
ridge_pipe = models_a["Ridge_Tuned"]
print("Best Ridge alpha:", ridge_pipe.named_steps["model"].alpha)
print("Best Lasso alpha:", models_a["Lasso_Tuned"].named_steps["model"].alpha)
"""))
    cells.append(md("""
#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.
- **OLS Linear Regression (`Baseline`):** Achieves Test RMSE **INR 15.82**, Test MAE **INR 9.78**, Test $R^2$ **0.9848**, and MAPE **11.88%**.
- **Ridge (`L2`), Lasso (`L1`), & ElasticNet (`L1+L2`):** Regularization stabilizes correlated OHLC coefficients (`Ridge_Tuned` RMSE **INR 15.82**, $R^2 = 0.9848$).
- **Log-Log Ridge (`Target & Feature Conditioned`):** Transforming both OHLC inputs and `Close` with `log1p` maintains $R^2 = 0.9847$ (RMSE **INR 15.86**) while reducing **Test MAE to INR 9.59** and slashing **Test MAPE from 11.88% to 8.42%**!
#### 2. Cross- Validation & Hyperparameter Tuning
- **Technique Used:** `GridSearchCV` paired with **`TimeSeriesSplit(n_splits=5)`** optimizing `neg_root_mean_squared_error` across log-spaced regularization grids (`alpha`).
- **Improvement:** `Ridge_Tuned` edges out unregularized OLS slightly in RMSE while guaranteeing numerical stability under VIF > 80; `Ridge_LogLog_Tuned` delivers a decisive **3.46 percentage-point MAPE improvement** across the post-crash INR 12-40 regime.
"""))

    cells.append(md("### ML Model - 2: Random Forest Regressor (Bagging Ensemble)"))
    cells.append(code("""
rf_df = res_a[res_a["Model"].isin(["RandomForest_Baseline", "RandomForest_Tuned"])].copy()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
rf_melt = rf_df.melt(id_vars="Model", value_vars=["Train_RMSE", "Test_RMSE"], var_name="Split", value_name="RMSE")
sns.barplot(data=rf_melt, x="Model", y="RMSE", hue="Split", palette=["#4c72b0", "#dd8452"], ax=axes[0])
axes[0].set_title("Random Forest: Train vs Test RMSE (Overfitting & Extrapolation Gap)")

# Visualize actual vs predicted around the 2018 peak
fig_avp = plot_actual_vs_predicted(
    d_te_a, y_te_a,
    {"Ridge_Tuned": preds_a["Ridge_Tuned"], "RandomForest_Tuned": preds_a["RandomForest_Tuned"]},
    title="Ridge vs Random Forest on Test Period (Nov 2017 - Nov 2020)",
    save_path=None,
)
plt.close(fig_avp)
axes[1].plot(d_te_a, y_te_a, label="Actual Close", color="black", lw=2.2)
axes[1].plot(d_te_a, preds_a["RandomForest_Tuned"], label="RandomForest_Tuned", color="#e31a1c", ls="--", lw=1.8)
axes[1].plot(d_te_a, preds_a["Ridge_Tuned"], label="Ridge_Tuned", color="#1f78b4", ls="-.", lw=1.8)
axes[1].set_title("Test Trajectory: Tree Ceiling vs Linear Extrapolation")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "18_model2_random_forest.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.
Random Forest averages decorrelated bootstrap decision trees. On Track A, `RandomForest_Baseline` yields Test RMSE **INR 21.18** ($R^2 = 0.9727$, MAPE **15.83%**), noticeably worse than Ridge (`INR 15.82`).
#### 2. Cross- Validation & Hyperparameter Tuning
`RandomizedSearchCV` (25 iterations, `TimeSeriesSplit(n_splits=5)`) over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, and `max_features` reduced train overfitting (`Train RMSE` moved from `3.38` to `6.93`), giving Test RMSE **INR 21.44** ($R^2 = 0.9720$).
#### 3. Why did Random Forest trail Ridge? (Business Impact)
**Decision trees cannot extrapolate beyond the training set's maximum target value (INR 361.96).** When Yes Bank hit INR 367.90–404.00 in mid-2018 inside the test set, Random Forest predictions hit a hard flat ceiling, inflating error during peak market valuations.
"""))

    cells.append(md("### ML Model - 3: XGBoost & Gradient Boosting Regressors (Boosting Ensembles)"))
    cells.append(code("""
boost_df = res_a[res_a["Model"].isin(["XGBoost_Baseline", "XGBoost_Tuned", "GradientBoosting_Tuned"])].copy()
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
b_melt = boost_df.melt(id_vars="Model", value_vars=["Train_RMSE", "Test_RMSE"], var_name="Split", value_name="RMSE")
sns.barplot(data=b_melt, x="Model", y="RMSE", hue="Split", palette=["#2ca02c", "#d62728"], ax=axes[0])
axes[0].set_title("Track A Boosting: Train vs Test RMSE")
axes[0].tick_params(axis="x", rotation=12)

# Track C comparison (Classical ARIMA(1,1,1) vs Naive Persistence vs ML Lag Models)
top_c = res_c.head(5).copy()
sns.barplot(data=top_c, x="Test_RMSE", y="Model", palette="viridis", ax=axes[1])
axes[1].axvline(naive_metrics["RMSE"], color="red", linestyle="--", lw=1.5, label=f"Naive Persistence ({naive_metrics['RMSE']:.2f})")
axes[1].axvline(arima_metrics["RMSE"], color="#ff7f00", linestyle=":", lw=1.8, label=f"Rolling ARIMA(1,1,1) ({arima_metrics['RMSE']:.2f})")
axes[1].set_title("Track C (1-Month-Ahead Causal Forecast): XGBoost Beats ARIMA & Naive!")
axes[1].legend(fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "19_model3_boosting_trackA_vs_trackC.png", bbox_inches="tight")
plt.show()
"""))
    cells.append(md("""
#### 1. Explain the ML Model used and it's performance using Evaluation metric Score Chart.
- On **Track A (OHLC)**, `GradientBoosting_Tuned` achieves Test RMSE **INR 20.78** ($R^2 = 0.9737$) and `XGBoost_Tuned` achieves Test RMSE **INR 27.47** ($R^2 = 0.9541$) despite near-zero `Train_RMSE` (**INR 1.05**)—a classic signature of tree overfitting + boundary clamping on continuous linear price manifolds.
- Conversely, on **Track C (Purely Causal 1-Month-Ahead Forecasting without current month Open/High/Low)**, **`XGBoost_Baseline` (Test RMSE = INR 37.12, $R^2 = 0.9136$)** and **`XGBoost_Tuned` (Test RMSE = INR 37.85, $R^2 = 0.9101$)** lead the benchmark, **beating both Classical Rolling `ARIMA(1,1,1)` (RMSE INR 39.12, $R^2 = 0.9040$) and the Naive Persistence baseline (`Close_{t-1}`, RMSE INR 39.35, $R^2 = 0.9028$)**!
#### 2. Cross-Validation & Hyperparameter Tuning / Improvement Check
`RandomizedSearchCV` (25 iterations, `TimeSeriesSplit(n_splits=5)`) over tree depth, learning rate, subsampling, and L1/L2 leaf regularization highlights an insightful non-stationary regime phenomenon: because the 2006–2017 CV folds were predominantly bullish, CV-selected parameters fit the pre-crisis slope more tightly (`Train RMSE 1.17` vs `1.26`), whereas the simpler `XGBoost_Baseline` generalized marginally better across the post-2018 collapse (`Test RMSE 37.12` vs `37.85`). On Track A, tree models still trailed linear models due to out-of-range extrapolation limits.
#### 3. Business Impact of Evaluation Metrics
- **RMSE (INR)** penalizes large rupee-value forecast misses (critical during sharp INR 160+ crashes like Sep 2018).
- **MAE (INR)** gives linear average error per share for routine portfolio valuation.
- **MAPE (%)** measures scale-independent accuracy—vital because a INR 10 miss at INR 15 (67%) is disastrous compared to a INR 10 miss at INR 350 (2.9%).
- **Adjusted $R^2$** guards against adding redundant correlated features.
"""))

    cells.append(md("### Comprehensive Model Comparison & Final Selection"))
    cells.append(code("""
# Master comparison chart across Track A models
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.barplot(data=res_a, x="Test_RMSE", y="Model", palette="coolwarm", ax=axes[0])
axes[0].set_title("Track A All Models: Test RMSE (INR)")

sns.barplot(data=res_a.sort_values("Test_MAPE_Pct"), x="Test_MAPE_Pct", y="Model", palette="mako", ax=axes[1])
axes[1].set_title("Track A All Models: Test MAPE (%)")
fig.tight_layout()
fig.savefig(FIG_DIR / "20_all_models_comparison.png", bbox_inches="tight")
plt.show()

# Actual vs Predicted for Top-2 Recommended Production Models
fig_top = plot_actual_vs_predicted(
    d_te_a, y_te_a,
    {"Ridge_Tuned (Best RMSE)": preds_a["Ridge_Tuned"], "Ridge_LogLog_Tuned (Best MAPE)": preds_a["Ridge_LogLog_Tuned"]},
    title="Test Set Actual vs Predicted: Ridge_Tuned vs Ridge_LogLog_Tuned (Nov 2017 - Nov 2020)",
    save_path=FIG_DIR / "21_final_actual_vs_predicted.png",
)
plt.show()
"""))

    cells.append(md("### Residual Diagnostics & Bootstrap 95% Confidence Intervals"))
    cells.append(code("""
# Residual diagnostics for Ridge_Tuned and Ridge_LogLog_Tuned
res_ridge = y_te_a - preds_a["Ridge_Tuned"]
res_loglog = y_te_a - preds_a["Ridge_LogLog_Tuned"]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].scatter(preds_a["Ridge_Tuned"], res_ridge, alpha=0.8, color="#1f78b4", label="Ridge_Tuned")
axes[0].scatter(preds_a["Ridge_LogLog_Tuned"], res_loglog, alpha=0.75, color="#1b9e77", marker="^", label="Ridge_LogLog_Tuned")
axes[0].axhline(0, color="black", linestyle="--", lw=1.2)
axes[0].set_title("Residuals vs Predicted Close Price (Test Set)")
axes[0].set_xlabel("Predicted Close (INR)")
axes[0].set_ylabel("Residual: Actual - Predicted (INR)")
axes[0].legend()

sns.histplot(res_ridge, kde=True, color="#1f78b4", alpha=0.5, label="Ridge_Tuned", ax=axes[1])
sns.histplot(res_loglog, kde=True, color="#1b9e77", alpha=0.45, label="Ridge_LogLog_Tuned", ax=axes[1])
axes[1].axvline(0, color="black", linestyle="--")
axes[1].set_title("Test Residual Error Distribution")
axes[1].set_xlabel("Residual (INR)")
axes[1].legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "22_residual_diagnostics.png", bbox_inches="tight")
plt.show()

# Bootstrap 95% CIs on Test Set (1,000 resamples)
rng = np.random.default_rng(42)
for label, pred in [("Ridge_Tuned", preds_a["Ridge_Tuned"]), ("Ridge_LogLog_Tuned", preds_a["Ridge_LogLog_Tuned"])]:
    rmses, mapes = [], []
    n = len(y_te_a)
    y_arr = y_te_a.to_numpy()
    for _ in range(1000):
        idx = rng.integers(0, n, size=n)
        rmses.append(np.sqrt(mean_squared_error(y_arr[idx], pred[idx])))
        mapes.append(mean_absolute_percentage_error(y_arr[idx], pred[idx]) * 100.0)
    print(f"{label:20s} | RMSE 95% CI: [{np.percentile(rmses, 2.5):.2f}, {np.percentile(rmses, 97.5):.2f}] | MAPE 95% CI: [{np.percentile(mapes, 2.5):.2f}%, {np.percentile(mapes, 97.5):.2f}%]")
"""))

    cells.append(md("""
### 1. Which Evaluation metrics did you consider for a positive business impact and why?
We prioritized **RMSE**, **MAE**, **MAPE**, and **Adjusted $R^2$**:
- **RMSE** penalizes large rupee-value shocks (essential during steep drawdowns).
- **MAPE** ensures percentage fairness across both INR 350+ blue-chip prices and INR 12 post-crash penny-stock prices.
- **Adjusted $R^2$** confirms real explanatory gain without feature bloat.

### 2. Which ML model did you choose from the above created models as your final prediction model and why?
We recommend a **dual-profile production pairing** from the regularized linear family:
- **Primary Model (`Ridge_Tuned`):** Lowest absolute error (**Test RMSE = INR 15.82**, **$R^2 = 0.9848$**, **Adj $R^2 = 0.9834$**), zero extrapolation ceiling, instantaneous sub-millisecond inference.
- **Scale-Fair Companion (`Ridge_LogLog_Tuned`):** Virtually identical $R^2$ (**0.9847**) and RMSE (**INR 15.86**), with **lowest MAE (INR 9.59)** and **29% lower MAPE (8.42% vs 11.88%)** across post-crash low prices.
- For **1-month-ahead pure forecasting** (when current-month High/Low are unknown), **`XGBoost_Baseline` / `XGBoost_Tuned` (Track C)** outperform Rolling `ARIMA(1,1,1)` (`RMSE 39.12`) and naive persistence (**RMSE INR 37.12 / 37.85 vs INR 39.35**).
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
    # 8. FUTURE WORK & DEPLOYMENT SANITY CHECK
    # ------------------------------------------------------------------
    cells.append(md("## ***8. Future Work (Model Persistence & Sanity Check)***"))
    cells.append(md("### 1. Save the best performing ml model in a pickle file or joblib file format for deployment process."))
    cells.append(code("""
best_ridge_path = save_model_artifact(
    models_a["Ridge_Tuned"],
    MODEL_DIR / "best_yes_bank_ohlc_model.joblib",
    metadata={
        "model_name": "Ridge_Tuned",
        "features": fsets["ohlc_base"],
        "metrics": res_a.loc[res_a["Model"] == "Ridge_Tuned"].iloc[0].to_dict(),
    },
)
best_loglog_path = save_model_artifact(
    models_a["Ridge_LogLog_Tuned"],
    MODEL_DIR / "best_yes_bank_loglog_model.joblib",
    metadata={
        "model_name": "Ridge_LogLog_Tuned",
        "features": fsets["ohlc_base"],
        "metrics": res_a.loc[res_a["Model"] == "Ridge_LogLog_Tuned"].iloc[0].to_dict(),
    },
)
print("Saved Ridge_Tuned       ->", best_ridge_path)
print("Saved Ridge_LogLog_Tuned->", best_loglog_path)
"""))

    cells.append(md("### 2. Again Load the saved model file and try to predict unseen data for a sanity check."))
    cells.append(code("""
reloaded = load_model_artifact(best_loglog_path)
sample_unseen = X_te_a.tail(5)
sample_actual = y_te_a.tail(5)
sample_dates = d_te_a.tail(5).dt.strftime("%b-%Y")
sample_preds = reloaded["model"].predict(sample_unseen)

sanity_df = pd.DataFrame({
    "Month": sample_dates.values,
    "Open": sample_unseen["Open"].values,
    "High": sample_unseen["High"].values,
    "Low": sample_unseen["Low"].values,
    "Actual_Close": sample_actual.values,
    "Predicted_Close": np.round(sample_preds, 2),
    "Abs_Error_INR": np.round(np.abs(sample_actual.values - sample_preds), 2),
})
display(sanity_df)
assert np.all(np.isfinite(sample_preds)), "Sanity check failed: non-finite predictions!"
print("Deployment sanity check PASSED.")
"""))

    cells.append(md("""
### ***Congrats! Your model is successfully created and ready for deployment on a live server for a real user interaction !!!***
"""))

    cells.append(md("""
# **Conclusion & Practical Business Recommendations**

### Key Takeaways
1. **Intra-Month Estimation Accuracy:** Regularized linear models (`Ridge_Tuned`, **RMSE INR 15.82, $R^2=0.9848$**) and scale-stabilized **`Ridge_LogLog_Tuned`** (**MAE INR 9.59, MAPE 8.42%, $R^2=0.9847$**) decisively outperform Random Forest (`RMSE INR 21.44`) and XGBoost (`RMSE INR 27.47`) on chronological out-of-sample OHLC regression because linear models extrapolate smoothly without tree-boundary clamping.
2. **Multicollinearity Resolved:** Base OHLC features exhibit severe multicollinearity (`VIF` 34.56–81.93). Transforming into `Mid_Price`, `HL_Range`, `Open_Position`, `Open_Gap`, and `Volatility_3M` cuts every `VIF` below **2.15** while retaining $R^2 = 0.9741$ (`Lasso_Tuned`).
3. **Why Pure Time-Series Lag Models Struggled in 2018:** On causal 1-month-ahead forecasting without current-month High/Low (`Track C`), `XGBoost_Baseline` (`RMSE INR 37.12`, $R^2 = 0.9136$) beats Rolling `ARIMA(1,1,1)` (**INR 39.12**) and naive persistence (**INR 39.35**), but exogenous corporate-governance shocks (Sep 2018 `-46.6%` drop, Apr 2019 `-38.9%` drop) cannot be foreseen from historical prices alone.

### Practical Recommendations
- **Deploy `Ridge_LogLog_Tuned` for Multi-Scale Valuation & Risk Monitoring:** Use Log-Log Ridge whenever stock prices span wide valuation regimes so low-priced recovery phases (INR 10–30) retain tight percentage accuracy (`8.42% MAPE`).
- **Couple Price Models with Governance & News Sentiment Triggers:** Monitor `HL_Pct_Range` (which surged 4.4x post-Sep 2018) alongside RBI/NPA regulatory filings and news sentiment NLP scores to flag structural breaks early.
- **Enforce Chronological Retraining & Drift Alerts:** Retrain monthly on rolling windows and trigger automated drift alerts whenever rolling 3-month MAPE exceeds 15% or `HL_Pct_Range` crosses 0.50.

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
