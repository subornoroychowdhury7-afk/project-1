# Yes Bank Stock Closing Price Prediction *(Research Prototype)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/subornoroychowdhury7-afk/project-1/blob/main/Yes_Bank_Stock_Closing_Price_Prediction.ipynb)

End-to-end, leakage-free **Machine Learning Regression & Walk-Forward Forecasting** research prototype analyzing **185 continuous monthly NSE OHLC observations (`Jul-2005` to `Nov-2020`)** of Yes Bank Limited (`data_YesBank_StockPrices.csv`), evaluating estimation and forecasting behavior across Yes Bank's rapid rise (**INR 404.00** peak high in Aug 2018; **INR 367.90** peak close in Jul 2018) and post-September 2018 Rana Kapoor governance collapse (**INR 11.95** close in Jul 2020).

> **Dataset Provenance & Scope Notice:** `data/data_YesBank_StockPrices.csv` contains 185 historical monthly Yes Bank OHLC observations provided in the project specification. This repository is a **research and evaluation prototype**, not a production trading or financial advisory service.

---

## Methodological Rigor & Critical Distinctions

1. **Contemporaneous Estimation (Tracks A & B) vs. Genuine 1-Month-Ahead Forecasting (Track C):**
   - **Tracks A & B** estimate `Close_t` from same-month `Open_t, High_t, Low_t`. Because `High_t` and `Low_t` are only known once month $t$ completes, **Track A ($R^2 = 0.9847$) CANNOT predict next month ahead-of-time**.
   - **Track C** performs **genuine 1-month-ahead causal forecasting** before month $t$ begins, using strictly `t-1..t-12` historical lags, trailing moving averages, `Close_Level_Std_3M` (INR level dispersion), `Return_Volatility_3M` (true % return volatility), and calendar encodings—and saves its own deployable forecasting bundle (`models/best_yes_bank_forecast_model.joblib`) using shared feature-engineering logic (`forecast_next_month_close()`).
2. **Strict CV-Based Model Selection (`CV_RMSE`) + Expanding Walk-Forward Evaluation:**
   - Candidate models are ranked and selected **exclusively via 5-fold `TimeSeriesSplit` `CV_RMSE` inside `X_train` (`Jul-2005 – Oct-2017`)**.
   - Track C is additionally evaluated under consistent **expanding-window walk-forward (rolling-origin) retraining** across all 35 held-out months (`Jan-2018 – Nov-2020`).
3. **Fail-Fast Validation, Time-Series Inference & Leakage Testing:**
   - `load_yesbank_data(..., strict=True)` immediately raises `ValueError` on nulls, duplicate dates, non-positive prices, OHLC violations, or missing month gaps.
   - Hypothesis tests pair **Newey-West HAC** (`maxlags=3`) autocorrelation-robust regression with exploratory Mann-Whitney U checks (framed as exploratory regime evidence, not causal proof), and CIs use **Moving Block Bootstrap (`block_size=3`, 2,000 draws)**.

---

## Key Empirical Results

### Track A — Contemporaneous Intra-Month Estimation (`Open_t, High_t, Low_t -> Close_t`, Estimation Only)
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

- **Track A Block Bootstrap (`b=3`) 95% CIs (`Ridge_LogLog_Tuned`):** RMSE `[8.79, 23.20]`, MAPE `[5.54%, 12.11%]`.
- **Track B (Contemporaneous Decollinearized, All VIF < 1.80):** CV-selected **`Lasso_Tuned`** (`CV_RMSE = 6.0211`) achieves Test RMSE **INR 20.81** ($R^2 = 0.9736$).

### Track C — Genuine 1-Month-Ahead Causal Forecasting (`Jan-2018 – Nov-2020`, 35 Held-Out Months)

#### 1. Fixed-Train CV Selection vs. Naïve Persistence
| Model | `CV_RMSE` *(Train)* | Test MAE | Test RMSE | Test $R^2$ | Test MAPE (%) |
|---|---:|---:|---:|---:|---:|
| **`Return_XGBoost_Tuned`** *(CV-Selected)* | **11.8713** | 25.4121 | 41.3462 | 0.8927 | 24.03% |
| `Return_Lasso_Tuned` | 11.9509 | 25.1800 | 40.7972 | 0.8956 | 24.23% |
| **`Naive_Persistence (Close_{t-1})`** | 12.0352 | **24.2406** | **39.3476** | **0.9028** | **23.03%** |
| `Lasso_Tuned` *(Level target)* | 12.4497 | 35.2942 | 51.6864 | 0.8324 | 40.84% |

#### 2. Consistent Expanding-Window Walk-Forward (Rolling-Origin) Comparison
| Model *(Retrained Monthly `< t`)* | Walk-Forward MAE | Walk-Forward RMSE | Walk-Forward $R^2$ | Walk-Forward MAPE (%) |
|---|---:|---:|---:|---:|
| **`WF_ARIMA(1,1,1)`** | 24.5671 | **39.1190** | **0.9040** | **22.24%** |
| `WF_Level_XGBoost(200,d=4,lr=0.05)` | 25.7528 | 39.1653 | 0.9037 | 28.23% |
| **`Naive_Persistence (Close_{t-1})`** | **24.2406** | 39.3476 | 0.9028 | 23.03% |
| `WF_Return_Ridge(alpha=10)` | 25.9108 | 40.5509 | 0.8968 | 23.98% |
| `WF_Return_XGBoost(50,d=2,lr=0.01)` | 25.0991 | 40.7635 | 0.8957 | 23.53% |
| `WF_Return_Lasso(alpha=0.01)` | 25.9234 | 40.8571 | 0.8953 | 23.94% |

> **Honest Forecasting Conclusion:** Although `Return_XGBoost_Tuned` won training cross-validation by a narrow margin (`11.87` vs. `12.04`), **Naïve Persistence (`RMSE INR 39.35, MAE 24.24, MAPE 23.03%`) and Walk-Forward `ARIMA(1,1,1)` (`RMSE INR 39.12, MAPE 22.24%`) outperform our ML models on the held-out crash horizon**, even under monthly walk-forward retraining. We explicitly conclude that ML models do not provide a repeatable edge over persistence for 1-month-ahead forecasting without exogenous corporate-governance/news inputs.

---

## Repository Structure

```text
project-1/
├── data/
│   └── data_YesBank_StockPrices.csv              # 185 monthly OHLC records (Jul-05 to Nov-20)
├── models/
│   ├── best_yes_bank_loglog_model.joblib         # Track A CV champion (estimation only)
│   ├── best_yes_bank_ohlc_model.joblib           # Track A raw-scale Ridge companion
│   └── best_yes_bank_forecast_model.joblib       # Track C CV-selected forecaster + feature list
├── outputs/
│   └── figures/                                  # 29 publication-ready UBM, model & SHAP charts
├── src/
│   ├── data_loader.py                            # Fail-fast strict validation (nulls, duplicates, OHLC, gaps)
│   ├── features.py                               # Causal lags, Return_Volatility_3M, Close_Level_Std_3M, VIF
│   ├── modeling.py                               # CV_RMSE selection, LogReturnTargetRegressor, walk-forward, bootstrap
│   └── visualization.py                          # Candlesticks, moving averages, actual-vs-predicted plots
├── tests/
│   └── test_pipeline.py                          # 5 unit tests (fail-fast loader, causality at/after mutation, parity, VIF, WF)
├── Yes_Bank_Stock_Closing_Price_Prediction.ipynb # Executed Colab-ready notebook (0 errors)
├── Yes_Bank_Stock_Price_Prediction_Insights.pptx # 11-slide executive presentation deck
├── Video_Presentation_Script.md                  # Slide-by-slide speaker script (~6 min; record video separately)
├── run_experiments.py                            # Aligned CLI experiment & verification runner
├── build_notebook.py                             # Reproducible notebook generator
├── build_presentation.py                         # Reproducible PPTX generator
└── requirements.txt                              # Clean UTF-8 cross-platform dependencies
```

> **Note on Video Deliverable:** This repository contains `Video_Presentation_Script.md`, not a recorded video file. Record and upload your presentation video separately if requested by the submission portal.

---

## Quickstart

```powershell
# 1. Create virtual environment & install cross-platform UTF-8 dependencies
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Run strengthened unit tests (fail-fast validation, causality parity, volatility, CV, walk-forward)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 3. Run full aligned CLI experiment suite
.\.venv\Scripts\python.exe run_experiments.py
```
