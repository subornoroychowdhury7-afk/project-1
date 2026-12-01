# Yes Bank Stock Closing Price Prediction — Video Presentation Script

**Target Duration:** ~6 minutes  
**Aligned Deck:** `Yes_Bank_Stock_Price_Prediction_Insights.pptx` (11 Slides)  
**Note:** Record your screen walkthrough using this script alongside the PPTX and upload the video separately if required by the portal.

---

### Slide 1 — Title Slide (~25 seconds)
> "Hello everyone. Today, I will walk you through my end-to-end machine learning project on **Yes Bank Stock Closing Price Prediction**. Using over 15 years of monthly OHLC data from July 2005 through November 2020, this project clearly separates **contemporaneous intra-month closing estimation** from **genuine 1-month-ahead causal forecasting**, using strict cross-validation model selection and time-series-aware diagnostics."

---

### Slide 2 — Business Context & Project Objectives (~35 seconds)
> "Let's start with the business context. Yes Bank grew rapidly from its 2005 listing to reach a **peak monthly close of 367.90 rupees in July 2018** and an **all-time intra-month high of 404.00 rupees in August 2018**. Following the **September 2018** RBI decision not to extend co-founder Rana Kapoor's tenure amid fraud and NPA disclosures, the stock declined **96.75% peak-to-trough**, closing at **11.95 rupees in July 2020**.
>
> To keep our methodology completely honest, we evaluate two distinct tasks: **Tracks A and B** estimate `Close_t` from same-month `Open`, `High`, and `Low` trading bounds, while **Track C** performs **genuine 1-month-ahead forecasting** before month *t* starts using only historical `t-1` through `t-12` data. Every champion model is selected exclusively on training cross-validation (`TimeSeriesSplit` `CV_RMSE`), never on the held-out test set."

---

### Slide 3 — Data Integrity Audit & ML Architecture (~35 seconds)
> "Across all **185 monthly observations**, our automated audit confirmed **zero missing values**, **zero duplicates**, **zero missing month gaps**, and **zero OHLC violations**. We enforced a strict **80/20 chronological split**: training on **July 2005 to October 2017** (148 months) and evaluating once on held-out **November 2017 to November 2020** (37 months). All scalers, feature transforms, and 5-fold `TimeSeriesSplit` hyperparameter searches were fitted strictly on training folds."

---

### Slide 4 — Price Action & Trend Structure (~30 seconds)
> "Slide 4 displays the **monthly candlestick chart** and **3-, 6-, and 12-month moving averages**. Through mid-2018, bullish candles tracked steadily above all three moving averages. Beginning in September 2018, wide bearish candles—highlighted by a **183.85-rupee** high-low range—and a decisive moving-average death cross confirm a prolonged structural bear regime."

---

### Slide 5 — Time-Series-Aware Hypothesis Testing (~40 seconds)
> "On Slide 5, we test three formal hypotheses while respecting time-series autocorrelation:
> 1. First, month *n*'s close correlates with month *n+1*'s open at **Pearson *r* = 0.99995** and **Spearman *ρ* = 0.99981** (*p* near zero).
> 2. Second, because consecutive monthly observations can be autocorrelated, we pair exploratory Mann-Whitney *U* tests with **Newey-West HAC autocorrelation-robust regression** (`maxlags = 3`). Both confirm a significant regime difference after September 2018—returns shifted by **-10.49 percentage points per month** (*p* = 0.0118) and log relative volatility jumped significantly (*p* = 7.97 × 10⁻⁸)—interpreted carefully as exploratory regime evidence rather than single-event causal proof.
> 3. Third, the Augmented Dickey-Fuller test shows raw `Close` is non-stationary (*p* = 0.3291), whereas log-returns are strongly stationary (*p* = 1.29 × 10⁻²¹)."

---

### Slide 6 — Feature Engineering: Multicollinearity & Target Conditioning (~35 seconds)
> "Raw `Open`, `High`, and `Low` exhibit high multicollinearity, with Variance Inflation Factors from **34.56 to 81.93**. Our Track B decollinearized features reduce all VIFs below **2.15**. We also proved empirically that **`StandardScaler` outperforms `MinMaxScaler`** on Ridge (`Test RMSE 15.82` vs `21.47`), avoiding penalty distortion on out-of-range test highs. Finally, applying **Log-Log `log1p` conditioning** cuts target skewness from **+1.26 to +0.02**."

---

### Slide 7 — Track A: Contemporaneous Estimation (`CV_RMSE` Selection) (~40 seconds)
> "Slide 7 shows our Track A estimation results, ranked strictly by **`TimeSeriesSplit` `CV_RMSE` on the training set**:
> - **`Ridge_LogLog_Tuned`** wins CV cleanly (`CV_RMSE = 5.23`), achieving **Test RMSE = 15.86 rupees**, **lowest MAE = 9.59 rupees**, **$R^2$ = 0.9847**, and cutting **Test MAPE by 29% relatively—from 11.88% down to 8.42%**.
> - Tree ensembles failed CV (`CV_RMSE 36.06–37.49`) because decision trees cannot extrapolate smoothly above expanding-CV price ceilings."

---

### Slide 8 — Held-Out Trajectories, Block Bootstrap CIs & Reload Checks (~35 seconds)
> "On Slide 8, instead of assuming independent observations, we compute **Moving Block Bootstrap (`block_size = 3`, 2,000 draws)** 95% confidence intervals that preserve serial autocorrelation: Track A `Ridge_LogLog_Tuned` achieves a tight **MAPE 95% CI of 5.54% to 12.11%**. Reloading our saved artifacts on held-out test examples confirms Track A estimates November 2020 at **14.04 rupees** (actual 14.67), while our Track C forecasting pipeline forecasts November 2020 from October-only history at **12.31 rupees**."

---

### Slide 9 — Track C: Genuine 1-Month-Ahead Causal Forecasting (~40 seconds)
> "Slide 9 covers **Track C**, our genuine 1-month-ahead forecasting experiment using only `t-1` to `t-12` historical lags. Predicting raw non-stationary price levels caused tree ensembles to fail expanding CV (`CV_RMSE 44.9–54.3`). By reformulating the target into **stationary log-returns (`LogReturnTargetRegressor`)**, **`Return_XGBoost_Tuned`** won strict CV selection (**`CV_RMSE = 11.90`**, beating Naive Persistence **12.04** and Lasso **12.38**) and achieved **Test RMSE = 41.09 rupees** ($R^2$ = 0.8941, **MAPE = 24.14%**). Post-hoc comparison with Rolling `ARIMA(1,1,1)` (**39.12**) confirms that no purely price-based lag model can anticipate sudden governance crashes without external news inputs. Track C is saved separately as `best_yes_bank_forecast_model.joblib`."

---

### Slide 10 — Model Explainability (~30 seconds)
> "On Slide 10, standardized weights, permutation importance, and SHAP values explain Track A clearly: `High` (**+73.69**) and `Low` (**+63.39**) anchor the monthly price envelope, while `Open` (**-52.96**) captures intra-month bearish versus bullish candle direction. Permutation importance ranks `High` (142.82) > `Low` (120.51) > `Open` (100.36)."

---

### Slide 11 — Practical Recommendations & Production Operationalization (~35 seconds)
> "To wrap up, I recommend four production practices:
> 1. **Separate deployment workflows**—run the saved Track C model (`best_yes_bank_forecast_model.joblib`) at month start for genuine ahead-of-month forecasting, and Track A (`best_yes_bank_loglog_model.joblib`) for intra-month closing valuation.
> 2. **Operationalize volatility triggers without look-ahead**—monitor lagged prior-month volatility (`Prev_HL_Pct_Range`) at month start, and trigger live risk alerts during the month whenever running `(High_so_far - Low_so_far) / Low_so_far` exceeds `0.50`.
> 3. **Pair price models with governance and news sentiment feeds**, rather than relying solely on historical price lags.
> 4. **Retrain monthly on expanding windows** with strict CV selection and automated drift alerts if rolling 3-month MAPE exceeds 15%.
>
> Thank you!"
