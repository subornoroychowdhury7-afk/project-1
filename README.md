# Yes Bank Stock Closing Price Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/subornoroychowdhury7-afk/project-1/blob/main/Yes_Bank_Stock_Closing_Price_Prediction.ipynb)

End-to-end, leakage-free **Machine Learning Regression & Causal Time-Series Forecasting** project analyzing **185 continuous monthly OHLC observations (`Jul-2005` to `Nov-2020`)** of Yes Bank Limited (`NSE: YESBANK`), evaluating predictive generalization across Yes Bank's rapid rise (**INR 404.00** peak high in Aug 2018; **INR 367.90** peak close in Jul 2018) and post-September 2018 Rana Kapoor governance collapse (**INR 11.95** close in Jul 2020).

---

## Methodological Rigor & Task Separation

1. **Strict CV-Based Model Selection (`CV_RMSE`):** Every candidate model is ranked and selected **exclusively via 5-fold `TimeSeriesSplit` cross-validation (`CV_RMSE`) inside the training window (`Jul-2005 – Oct-2017`)**. The held-out test set (`Nov-2017 – Nov-2020`) is never used for model selection.
2. **Contemporaneous Estimation (Tracks A & B) vs. Genuine 1-Month-Ahead Forecasting (Track C):**
   - **Track A & Track B** predict `Close_t` from same-month `Open_t, High_t, Low_t` (intra-month estimation, since `High_t` and `Low_t` are only fully known at month end).
   - **Track C** performs **genuine 1-month-ahead causal forecasting** before month $t$ begins, using strictly `t-1..t-12` historical lags, trailing moving averages, volatility, and calendar encodings—and saves its own deployable forecasting artifact (`models/best_yes_bank_forecast_model.joblib`) with an end-to-end inference helper (`forecast_next_month_close()`).
3. **Time-Series-Aware Inference:** Hypothesis tests combine **Newey-West HAC** autocorrelation-robust regression with exploratory Mann-Whitney U checks (framed as exploratory regime-difference evidence, not single-event causal proof). Confidence intervals use **Moving Block Bootstrap (`block_size=3`, 2,000 draws)** rather than i.i.d. resampling.

---

## Key Empirical Results

### Track A — Contemporaneous Intra-Month Estimation (`Open_t, High_t, Low_t -> Close_t`)
Chronological 80/20 split (`Train: Jul-2005 – Oct-2017 [148 rows]` | `Test: Nov-2017 – Nov-2020 [37 rows]`):

| Model *(Sorted by `CV_RMSE`)* | Selection Status | `CV_RMSE` | Test MAE | Test RMSE | Test $R^2$ | Test MAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| **`Ridge_LogLog_Tuned`** | **Selected by CV (#1)** | **5.2341** | **9.5860** | 15.8589 | 0.9847 | **8.42%** |
| `LinearRegression_Baseline` | Benchmark | 5.3352 | 9.7843 | 15.8218 | 0.9848 | 11.88% |
| `Ridge_Tuned` *(Companion)* | Benchmark | 5.3353 | 9.7847 | **15.8216** | **0.9848** | 11.88% |
| `Lasso_Tuned` | Benchmark | 5.3651 | 9.9147 | 15.8700 | 0.9847 | 12.01% |
| `ElasticNet_Tuned` | Benchmark | 5.4538 | 10.4957 | 16.0403 | 0.9843 | 12.51% |
| `GradientBoosting_Tuned` | Benchmark | 36.0574 | 11.8431 | 20.7766 | 0.9737 | 13.31% |
| `RandomForest_Tuned` | Benchmark | 36.6986 | 14.0000 | 21.6129 | 0.9716 | 16.19% |
| `XGBoost_Tuned` | Benchmark | 37.4939 | 14.7550 | 27.5040 | 0.9539 | 14.58% |

- **Track A Moving Block Bootstrap (`b=3`) 95% CIs (`Ridge_LogLog_Tuned`):** RMSE `[8.79, 23.20]`, MAPE `[5.54%, 12.11%]`.
- **Track B (Contemporaneous Decollinearized, All VIF < 2.15):** CV-selected **`Lasso_Tuned`** (`CV_RMSE = 6.0445`) achieves Test RMSE **INR 20.61** ($R^2 = 0.9741$).

### Track C — Genuine 1-Month-Ahead Causal Forecasting (`t-1..t-12 -> Close_t`)
Chronological 80/20 split (`Train: Jul-2006 – Dec-2017 [138 rows]` | `Test: Jan-2018 – Nov-2020 [35 rows]`):

| Model *(Sorted by `CV_RMSE`)* | Selection Status | `CV_RMSE` | Test MAE | Test RMSE | Test $R^2$ | Test MAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| **`Return_XGBoost_Tuned`** | **Selected by CV (#1)** | **11.8968** | **25.3717** | **41.0852** | **0.8941** | **24.14%** |
| `Return_Lasso_Tuned` | Benchmark | 11.9509 | 25.1800 | 40.7972 | 0.8956 | 24.23% |
| `Naive Persistence (Close_{t-1})` | Baseline | 12.0352 | 24.2406 | 39.3476 | 0.9028 | 23.03% |
| `Lasso_Tuned` *(Level target)* | Benchmark | 12.3827 | 34.9409 | 50.2340 | 0.8417 | 40.26% |
| `XGBoost_Baseline` *(Level, Post-hoc only)* | Post-Hoc Diagnostic | 54.2554 | 22.7306 | 37.1168 | 0.9136 | 25.17% |
| `Rolling 1-Step ARIMA(1,1,1)` | Post-Hoc Time-Series | — | 24.5671 | 39.1190 | 0.9040 | 22.24% |

- **Track C Moving Block Bootstrap (`b=3`) 95% CIs (`Return_XGBoost_Tuned`):** RMSE `[19.72, 60.31]`, MAPE `[16.73%, 32.73%]`.

---

## Repository Structure

```text
project-1/
├── data/
│   └── data_YesBank_StockPrices.csv              # 185 monthly OHLC records (Jul-05 to Nov-20)
├── models/
│   ├── best_yes_bank_loglog_model.joblib         # Track A CV champion (contemporaneous estimation)
│   ├── best_yes_bank_ohlc_model.joblib           # Track A raw-scale Ridge companion
│   └── best_yes_bank_forecast_model.joblib       # Track C CV champion (1-month-ahead forecasting)
├── outputs/
│   └── figures/                                  # 29 publication-ready UBM, model & SHAP charts
├── src/
│   ├── data_loader.py                            # Schema, continuity, & OHLC boundary validation
│   ├── features.py                               # Causal lags, rolling MAs, VIF multicollinearity tools
│   ├── modeling.py                               # CV_RMSE selection, LogReturnTargetRegressor, block bootstrap, inference
│   └── visualization.py                          # Candlesticks, moving averages, actual-vs-predicted plots
├── tests/
│   └── test_pipeline.py                          # 5 unit tests (integrity, leakage, VIF, CV order, Track C roundtrip)
├── Yes_Bank_Stock_Closing_Price_Prediction.ipynb # Executed Colab-ready notebook (0 errors)
├── Yes_Bank_Stock_Price_Prediction_Insights.pptx # 11-slide executive presentation deck
├── Video_Presentation_Script.md                  # Slide-by-slide speaker script (~6 min; record video separately)
├── run_experiments.py                            # Aligned CLI experiment & verification runner
├── build_notebook.py                             # Reproducible notebook generator
├── build_presentation.py                         # Reproducible PPTX generator
└── requirements.txt                              # Clean UTF-8 cross-platform dependencies
```

> **Note on Video Deliverable:** `Video_Presentation_Script.md` provides the aligned narration script for the 11-slide Insights PPTX. Record and upload your video file separately if required by the submission portal.

---

## Quickstart

```powershell
# 1. Create virtual environment & install cross-platform UTF-8 dependencies
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Run automated unit tests (data audit, zero leakage, VIF, CV sorting, Track C inference)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 3. Run full aligned CLI experiment suite (Tracks A, B, C, HAC tests, ARIMA, block bootstrap, artifacts)
.\.venv\Scripts\python.exe run_experiments.py
```
