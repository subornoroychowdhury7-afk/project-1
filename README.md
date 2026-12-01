# Yes Bank Stock Closing Price Prediction (ML Capstone Project)

End-to-end, leakage-free Machine Learning Regression & Causal Time-Series Forecasting solution for predicting Yes Bank's monthly closing stock price (`Jul-2005` to `Nov-2020`, 185 observations).

## Project Structure

- `data/data_YesBank_StockPrices.csv` — Monthly OHLC stock price dataset (`Jul-05` to `Nov-20`).
- `src/` — Modular production-grade Python package:
  - `data_loader.py` — Schema, continuity, and OHLC consistency validation.
  - `features.py` — Causal lag/rolling engineering, decollinearized OHLC transforms, and VIF diagnostics.
  - `modeling.py` — Chronological splitting, `TimeSeriesSplit` Grid/RandomizedSearchCV, Log-Log target conditioning, metrics, and `joblib` persistence.
  - `visualization.py` — UBM-compliant financial charts (candlesticks, moving averages, actual vs. predicted).
- `Yes_Bank_Stock_Closing_Price_Prediction.ipynb` — Complete executed notebook (16 UBM charts, 3 hypothesis tests, 3 modeling tracks, SHAP explainability, deployment sanity check).
- `Yes_Bank_Stock_Price_Prediction_Insights.pptx` — 11-slide executive Insights PPTX deck with embedded analysis visuals.
- `Video_Presentation_Script.md` — Slide-by-slide speaker script (~6 minutes) aligned with the Insights PPTX.
- `models/` — Serialized production artifacts (`best_yes_bank_ohlc_model.joblib`, `best_yes_bank_loglog_model.joblib`).
- `outputs/figures/` — 25 publication-ready figures exported during notebook execution.
- `run_experiments.py` — Standalone CLI verification runner.

## Quickstart

```powershell
.\.venv\Scripts\python.exe run_experiments.py
```
