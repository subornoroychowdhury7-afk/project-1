# Yes Bank Stock Closing Price Prediction *(Research Prototype)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/subornoroychowdhury7-afk/project-1/blob/main/Yes_Bank_Stock_Closing_Price_Prediction.ipynb)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Predictor_App-FF4B4B?logo=streamlit&logoColor=white)](https://github.com/subornoroychowdhury7-afk/project-1/blob/main/app.py)

### Project Quick Links
- **GitHub Repository:** [subornoroychowdhury7-afk/project-1](https://github.com/subornoroychowdhury7-afk/project-1)
- **Google Colab Notebook:** [Open in Google Colab](https://colab.research.google.com/github/subornoroychowdhury7-afk/project-1/blob/main/Yes_Bank_Stock_Closing_Price_Prediction.ipynb)
- **Interactive Streamlit Predictor:** [app.py](https://github.com/subornoroychowdhury7-afk/project-1/blob/main/app.py) — run locally (`streamlit run app.py`) or 1-click deploy on [share.streamlit.io](https://share.streamlit.io/) *(live cloud URL can be added here once deployed)*
- **Executive Insights Deck (12 Slides):** [Yes_Bank_Stock_Price_Prediction_Insights.pptx](https://github.com/subornoroychowdhury7-afk/project-1/blob/main/Yes_Bank_Stock_Price_Prediction_Insights.pptx)

End-to-end, leakage-free **Machine Learning Regression & Walk-Forward Forecasting** research prototype analyzing **185 continuous monthly NSE OHLC observations (`Jul-2005` to `Nov-2020`)** of Yes Bank Limited (`data_YesBank_StockPrices.csv`), evaluating estimation and forecasting behavior across Yes Bank's rapid rise (**INR 404.00** peak high in Aug 2018; **INR 367.90** peak close in Jul 2018) and post-September 2018 Rana Kapoor governance collapse (**INR 11.95** close in Jul 2020).

> **Dataset Provenance & Scope Notice:** `data/data_YesBank_StockPrices.csv` contains 185 historical monthly Yes Bank OHLC observations provided in the project specification. This repository is a **research and evaluation prototype**, not a production trading or financial advisory service.

---

## Methodological Rigor & Critical Distinctions

1. **Contemporaneous Estimation (Tracks A & B) vs. Genuine 1-Month-Ahead Forecasting (Track C):**
   - **Tracks A & B** estimate `Close_t` from same-month `Open_t, High_t, Low_t`. Because `High_t` and `Low_t` are only known once month $t$ completes, **Track A ($R^2 = 0.9847$) CANNOT predict next month ahead-of-time**.
   - **Track C** performs **genuine 1-month-ahead causal forecasting** before month $t$ begins, using strictly `t-1..t-12` historical lags, trailing moving averages, `Close_Level_Std_3M` (INR level dispersion), `Return_Volatility_3M` (true % return volatility), and calendar encodings—and saves its own reproducible forecasting bundle (`models/best_yes_bank_forecast_model.joblib`) using shared feature-engineering logic (`forecast_next_month_close()`).
2. **Strict CV-Based Model Selection (`CV_RMSE`) + Expanding Walk-Forward Evaluation:**
   - Candidate models are ranked and selected **exclusively via 5-fold `TimeSeriesSplit` `CV_RMSE` inside `X_train` (`Jul-2005 – Oct-2017`)**.
   - Track C is additionally evaluated under consistent **expanding-window walk-forward (rolling-origin) retraining** across all 35 held-out months (`Jan-2018 – Nov-2020`).
3. **Fail-Fast Validation, Stationary Time-Series Inference & Leakage Testing:**
   - `load_yesbank_data(..., strict=True)` immediately raises `ValueError` on nulls, duplicate dates, non-positive prices, OHLC violations, or missing month gaps.
   - **Hypothesis Test 1 (`Close[n]` vs `Open[n+1]`):** Retains level correlations (`r = 0.99995, rho = 0.99981`) strictly as a **descriptive continuity finding** without i.i.d. level $p$-values (since price levels are non-stationary); formal inference uses stationary opening gaps (`Open_Gap_Pct`: `std = 1.24%`, ADF $p = 1.49 \times 10^{-18}$, Newey-West HAC $p = 4.03 \times 10^{-7}$, Block Bootstrap 95% CI `[+0.27%, +0.62%]`) and stationary return continuity (`Open_Return` vs `Prev_Close_Return`: `r = 0.9953`, Block Bootstrap 95% CI `[0.9923, 0.9971]`, HAC slope `1.0002`, 3-month Block Permutation $p = 0.0005$).
   - **Hypothesis Test 2 (Regime Shifts):** Pairs **Newey-West HAC** (`maxlags=3`) autocorrelation-robust regression with exploratory Mann-Whitney U checks (framed as exploratory regime evidence, not causal proof), and CIs use **Moving Block Bootstrap (`block_size=3`, 2,000 draws)**.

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
| `RandomForest_Baseline` | Benchmark | 36.7780 | 13.7510 | 21.1816 | 0.9727 | 15.83% |
| `XGBoost_Tuned` | Benchmark | 37.4939 | 14.7550 | 27.5040 | 0.9539 | 14.58% |
| `XGBoost_Baseline` | Benchmark | 37.5467 | 13.9148 | 25.1848 | 0.9614 | 13.73% |

- **Track A Block Bootstrap (`b=3`) 95% CIs (`Ridge_LogLog_Tuned`):** RMSE `[8.79, 23.20]`, MAPE `[5.54%, 12.11%]`.
- **Track B (Contemporaneous Decollinearized, All VIF < 1.80):** CV-selected **`Lasso_Tuned`** (`CV_RMSE = 6.0211`) achieves Test RMSE **INR 20.81** ($R^2 = 0.9736$).

### Track C — Genuine 1-Month-Ahead Causal Forecasting (`Jan-2018 – Nov-2020`, 35 Held-Out Months)

#### 1. Fixed-Train CV Selection vs. Naïve Persistence *(Full Suite Including Non-Selected Baselines)*
| Model *(Sorted by `CV_RMSE`)* | Selection Status | `CV_RMSE` *(Train)* | Test MAE | Test RMSE | Test $R^2$ | Test MAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| **`Return_XGBoost_Tuned`** *(Log-return)* | **Selected by CV (#1)** | **11.8713** | 25.4121 | 41.3462 | 0.8927 | 24.03% |
| `Return_Lasso_Tuned` *(Log-return)* | Non-selected | 11.9509 | 25.1800 | 40.7972 | 0.8956 | 24.23% |
| **`Naive_Persistence (Close_{t-1})`** | **Baseline Benchmark** | 12.0352 | **24.2406** | **39.3476** | **0.9028** | **23.03%** |
| `Lasso_Tuned` *(Level target)* | Non-selected | 12.4497 | 35.2942 | 51.6864 | 0.8324 | 40.84% |
| `ElasticNet_Tuned` *(Level target)* | Non-selected | 12.7346 | 38.5973 | 57.2248 | 0.7945 | 45.73% |
| `Ridge_Tuned` *(Level target)* | Non-selected | 12.8857 | 38.0796 | 56.5468 | 0.7994 | 45.17% |
| `LinearRegression_Baseline` *(Level)* | Non-selected | 23.5911 | 35.3750 | 52.4582 | 0.8273 | 41.00% |
| `RandomForest_Tuned` *(Level target)* | Non-selected | 44.8645 | 34.9692 | 48.2909 | 0.8537 | 40.48% |
| `RandomForest_Baseline` *(Level target)* | Non-selected | 45.3716 | 33.5033 | 47.7493 | 0.8569 | 37.62% |
| `GradientBoosting_Tuned` *(Level target)* | Non-selected | 46.7834 | 36.6476 | 53.2414 | 0.8221 | 40.53% |
| `XGBoost_Tuned` *(Level target)* | Non-selected | 48.1652 | 30.8995 | 40.0137 | 0.8995 | 41.79% |
| `XGBoost_Baseline` *(Level target)* | Non-selected *(Worst CV)* | 54.5351 | 23.3980 | 37.9548 | 0.9096 | 26.26% |

#### 2. Consistent Expanding-Window Walk-Forward (Rolling-Origin) Comparison
| Model *(Retrained Monthly `< t`)* | Walk-Forward MAE | Walk-Forward RMSE | Walk-Forward $R^2$ | Walk-Forward MAPE (%) |
|---|---:|---:|---:|---:|
| **`WF_ARIMA(1,1,1)`** | 24.5671 | **39.1190** | **0.9040** | **22.24%** |
| `WF_Level_XGBoost(200,d=4,lr=0.05)` | 25.7528 | 39.1653 | 0.9037 | 28.23% |
| **`Naive_Persistence (Close_{t-1})`** | **24.2406** | 39.3476 | 0.9028 | 23.03% |
| `WF_Return_Ridge(alpha=10)` | 25.9108 | 40.5509 | 0.8968 | 23.98% |
| `WF_Return_XGBoost(50,d=2,lr=0.01)` | 25.0991 | 40.7635 | 0.8957 | 23.53% |
| `WF_Return_Lasso(alpha=0.01)` | 25.9234 | 40.8571 | 0.8953 | 23.94% |

> **Precise Forecasting Conclusion:**
> - **Fixed-Train Test Split:** The CV-selected return-target model **`Return_XGBoost_Tuned` (`Test RMSE = INR 41.35`, `MAE = INR 25.41`, `MAPE = 24.03%`) did not beat the Naïve Persistence benchmark (`RMSE = INR 39.35`, `MAE = INR 24.24`, `MAPE = 23.03%`)** on the held-out period. While non-selected **`XGBoost_Baseline`** achieved a lower held-out test RMSE (`INR 37.95`) and MAE (`INR 23.40`), its training `CV_RMSE` was much worse (`54.54`, worst in the suite) and its test `MAPE` was worse (`26.26%`) than persistence—confirming why CV-based selection rejected it rather than peeking at test metrics.
> - **Expanding Walk-Forward Evaluation:** Under monthly retraining, no single model wins every metric: `WF_ARIMA(1,1,1)` leads on RMSE (`39.12`) and MAPE (`22.24%`), `Naive_Persistence` leads on MAE (`24.24`), and `WF_Level_XGBoost` achieves a marginally lower RMSE than persistence (`39.17` vs `39.35`) but worse MAE (`25.75`) and worse MAPE (`28.23%`). Thus, **no ML approach demonstrated a consistent advantage across the walk-forward metrics** without exogenous corporate-governance/news inputs.

---

## Repository Structure

```text
project-1/
├── .streamlit/
│   └── config.toml                               # Clean corporate Streamlit theme configuration
├── data/
│   └── data_YesBank_StockPrices.csv              # 185 monthly OHLC records (Jul-05 to Nov-20)
├── models/
│   ├── best_yes_bank_loglog_model.joblib         # Track A CV champion (estimation only)
│   ├── best_yes_bank_ohlc_model.joblib           # Track A raw-scale Ridge companion
│   └── best_yes_bank_forecast_model.joblib       # Track C CV-selected forecaster + feature list
├── outputs/
│   ├── figures/                                  # 30 UBM, Naive-baseline hero, model & SHAP charts
│   └── reproducibility_log.txt                   # Full verified unittest + run_experiments.py output transcript
├── src/
│   ├── data_loader.py                            # Fail-fast validation (Jul-05 & ISO dates, in-memory stream support, OHLC, gaps)
│   ├── features.py                               # Causal lags, Return_Volatility_3M, Close_Level_Std_3M, VIF
│   ├── modeling.py                               # CV_RMSE selection, LogReturnTargetRegressor, stationary H1, WF
│   └── visualization.py                          # Candlesticks, MAs, actual-vs-predicted & Naive hero plots
├── tests/
│   └── test_pipeline.py                          # 8 unit tests (multi-format CSV, parity, VIF, H1, WF, Streamlit AppTest)
├── app.py                                        # Interactive Streamlit predictor web app (in-memory CSV upload, Track C & Track A)
├── Yes_Bank_Stock_Closing_Price_Prediction.ipynb # Executed Colab-ready notebook (0 errors)
├── Yes_Bank_Stock_Price_Prediction_Insights.pptx # 12-slide deck leading with Naive-baseline vs ML verdict
├── run_experiments.py                            # Aligned CLI experiment & verification runner
├── build_notebook.py                             # Reproducible notebook generator
├── build_presentation.py                         # Reproducible PPTX generator
└── requirements.txt                              # Clean UTF-8 pinned dependencies (incl. xgboost==3.4.1, streamlit==1.68.0)
```

---

## Quickstart & Streamlit Web Predictor

```powershell
# 1. Create virtual environment & install pinned cross-platform UTF-8 dependencies
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Run all 8 unit tests (multi-format loader, causality parity, VIF, H1, walk-forward, Streamlit AppTest)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 3. Run full aligned CLI experiment suite
.\.venv\Scripts\python.exe run_experiments.py

# 4. Launch the interactive Streamlit predictor web app locally
.\.venv\Scripts\streamlit.exe run app.py
```

> **One-Click Cloud Deployment (Streamlit Community Cloud):** Select repository `subornoroychowdhury7-afk/project-1`, branch `main`, and main file path `app.py` at [share.streamlit.io](https://share.streamlit.io/) — all dependencies (including `xgboost==3.4.1`, `shap==0.54.1`, and `streamlit==1.68.0`) are pinned in `requirements.txt`.
