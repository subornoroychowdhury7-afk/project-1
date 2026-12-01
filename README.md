# Yes Bank Stock Closing Price Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/subornoroychowdhury7-afk/project-1/blob/main/Yes_Bank_Stock_Closing_Price_Prediction.ipynb)

End-to-end, leakage-free **Machine Learning Regression & Time-Series Forecasting** capstone analyzing **185 continuous monthly OHLC observations (`Jul-2005` to `Nov-2020`)** of Yes Bank Limited (`NSE: YESBANK`), evaluating predictive generalization across Yes Bank's rapid ascent (**INR 404.00** peak) and post-September 2018 Rana Kapoor governance collapse (**INR 11.95** trough).

---

## Key Empirical Results

### Track A — Contemporaneous OHLC Regression (`Open, High, Low -> Close`)
Chronological 80/20 split (`Train: Jul-2005 – Oct-2017 [148 rows]` | `Test: Nov-2017 – Nov-2020 [37 rows]`):

| Model | Test MAE (INR) | Test RMSE (INR) | Test $R^2$ | Test Adj. $R^2$ | Test MAPE (%) |
|---|---:|---:|---:|---:|---:|
| **`Ridge_Tuned`** | 9.7847 | **15.8216** | **0.9848** | **0.9834** | 11.88% |
| `LinearRegression_Baseline` | 9.7843 | 15.8218 | 0.9848 | 0.9834 | 11.88% |
| **`Ridge_LogLog_Tuned`** *(Target-Conditioned)* | **9.5860** | 15.8589 | 0.9847 | 0.9833 | **8.42%** |
| `Lasso_Tuned` | 9.9147 | 15.8700 | 0.9847 | 0.9833 | 12.01% |
| `ElasticNet_Tuned` | 10.4957 | 16.0403 | 0.9843 | 0.9829 | 12.51% |
| `GradientBoosting_Tuned` | 11.8431 | 20.7766 | 0.9737 | 0.9713 | 13.31% |
| `RandomForest_Tuned` | 15.3990 | 21.4410 | 0.9720 | 0.9695 | 19.87% |
| `XGBoost_Tuned` | 15.1564 | 27.4655 | 0.9541 | 0.9499 | 13.78% |

### Additional Benchmarks & Diagnostics
- **Track B (Decollinearized OHLC + Lags, all VIF < 2.15):** `Lasso_Tuned` achieves **Test RMSE = INR 20.61** ($R^2 = 0.9741$).
- **Track C (Purely Causal 1-Month-Ahead Forecasting — No Current-Month High/Low):** **`XGBoost_Baseline`** achieves **Test RMSE = INR 37.12** ($R^2 = 0.9136$) and `XGBoost_Tuned` achieves **Test RMSE = INR 37.85** ($R^2 = 0.9101$), beating both **Rolling 1-Step `ARIMA(1,1,1)` (`RMSE = INR 39.12`, $R^2 = 0.9040$)** and **Naive Persistence (`RMSE = INR 39.35`, $R^2 = 0.9028$)**.
- **Hypothesis Testing:**
  - `Close(n)` vs `Open(n+1)`: Pearson $r = 0.99995$, Spearman $\rho = 0.99981$ ($p \approx 0$).
  - Pre- vs Post-Sep 2018 Crisis: Median return fell `+2.85% -> -8.49%` (Mann-Whitney $p = 0.0058$) while relative intra-month volatility `(High - Low) / Low` jumped **4.4x** (`0.242 -> 1.056`, $p = 1.35 \times 10^{-7}$).
  - ADF Stationarity: Raw `Close` is non-stationary ($p = 0.3291$); log-returns $\Delta \ln(\text{Close})$ are stationary ($p = 1.29 \times 10^{-21}$).

---

## Repository Structure

```text
yes-bank/
├── data/
│   └── data_YesBank_StockPrices.csv             # 185 monthly OHLC records (Jul-05 to Nov-20)
├── models/
│   ├── best_yes_bank_ohlc_model.joblib          # Tuned Ridge pipeline (best absolute RMSE)
│   └── best_yes_bank_loglog_model.joblib        # Tuned Log-Log Ridge pipeline (best MAPE: 8.42%)
├── outputs/
│   └── figures/                                 # 29 publication-ready UBM, model & SHAP charts
├── src/
│   ├── data_loader.py                           # Schema, continuity, & OHLC boundary validation
│   ├── features.py                              # Causal lags, rolling MAs, VIF multicollinearity tools
│   ├── modeling.py                              # Chronological splitting, TimeSeriesSplit CV, persistence
│   └── visualization.py                         # Candlesticks, moving averages, actual-vs-predicted plots
├── Yes_Bank_Stock_Closing_Price_Prediction.ipynb # Executed Colab-ready notebook (0 errors)
├── Yes_Bank_Stock_Price_Prediction_Insights.pptx # 11-slide executive presentation deck
├── Video_Presentation_Script.md                 # Slide-by-slide speaker script (~6 min)
├── run_experiments.py                           # End-to-end CLI experiment & verification runner
├── build_notebook.py                            # Reproducible notebook generator
├── build_presentation.py                        # Reproducible PPTX generator
└── requirements.txt                             # Locked Python dependencies
```

---

## Quickstart

```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Run automated unit tests (data audit, zero-leakage features, VIF, chronological split)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 3. Run end-to-end experiments & verification
.\.venv\Scripts\python.exe run_experiments.py
```

Or click **Open in Colab** at the top of this README — the notebook automatically bootstraps the repository and dependencies when executed in Google Colab.
