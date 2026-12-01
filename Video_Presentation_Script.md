# Yes Bank Stock Closing Price Prediction — Video Presentation Script

**Target Duration:** ~6 minutes  
**Aligned Deck:** `Yes_Bank_Stock_Price_Prediction_Insights.pptx` (11 Slides)  
**Note:** This repository provides the script below—record and upload the actual presentation video separately if requested by the company portal.

---

### Slide 1 — Title Slide (~25 seconds)
> "Hello everyone. Today, I will walk you through my end-to-end machine learning research prototype on **Yes Bank Stock Closing Price Prediction**. Analyzing 185 monthly OHLC observations from July 2005 through November 2020, this project strictly separates **contemporaneous intra-month estimation** from **walk-forward 1-month-ahead forecasting**, using fail-fast data validation and cross-validation-only model selection."

---

### Slide 2 — Business Context, Provenance & Task Separation (~40 seconds)
> "Let's start with the context and dataset provenance. The dataset contains 185 monthly NSE Yes Bank OHLC records from July 2005 to November 2020. Yes Bank reached a **peak monthly close of 367.90 rupees in July 2018** and an **all-time intra-month high of 404.00 rupees in August 2018**, before falling **96.75% peak-to-trough** to close at **11.95 rupees in July 2020** following the September 2018 Rana Kapoor governance crisis.
>
> Crucially, I separate two distinct tasks: **Tracks A and B** estimate `Close_t` from same-month `Open`, `High`, and `Low`—which is estimation only, because `High` and `Low` are not known until the month ends. **Track C** evaluates genuine 1-month-ahead forecasting using only historical `t-1` through `t-12` data. On Track C, I'll show honestly that Naïve Persistence and Walk-Forward ARIMA outperform ML on the held-out crash horizon."

---

### Slide 3 — Fail-Fast Data Audit & ML Architecture (~35 seconds)
> "Our data loader enforces **fail-fast validation** in strict mode—raising a `ValueError` immediately if any missing value, duplicate date, non-positive price, OHLC violation, or monthly gap appears. Our dataset passes every check with zero defects. We enforce an **80/20 chronological split**—training on July 2005 to October 2017 and testing on November 2017 to November 2020—with identical shared feature logic verified to numerical precision between training and inference."

---

### Slide 4 — Price Action & Trend Structure (~30 seconds)
> "Slide 4 shows the **monthly candlestick chart** and **3-, 6-, and 12-month moving averages**. Through mid-2018, bullish candles stayed above all three moving averages. Starting in September 2018, wide bearish candles—highlighted by a **183.85-rupee** high-low range—and a moving-average death cross confirm a structural bear regime."

---

### Slide 5 — Time-Series-Aware Hypothesis Testing (~40 seconds)
> "On Slide 5, we test three hypotheses while accounting for autocorrelation:
> 1. Prior month `Close(n)` correlates with `Open(n+1)` at **Pearson *r* = 0.99995** and **Spearman *ρ* = 0.99981**.
> 2. We pair exploratory Mann-Whitney *U* checks with **Newey-West HAC autocorrelation-robust regression** (`maxlags = 3`). Both indicate a significant post-September 2018 regime difference—returns shifted **-10.49 percentage points per month** (*p* = 0.0118) and log relative volatility rose sharply (*p* = 7.97 × 10⁻⁸)—properly interpreted as exploratory regime evidence rather than single-event causal proof.
> 3. The ADF test confirms raw `Close` is non-stationary (*p* = 0.3291), while log-returns are stationary (*p* = 1.29 × 10⁻²¹)."

---

### Slide 6 — Feature Engineering: Return Volatility, Multicollinearity & Conditioning (~35 seconds)
> "We explicitly distinguish **price-level dispersion (`Close_Level_Std_3M`)** from true **historical return volatility (`Return_Volatility_3M`)**. Using `Return_Volatility_3M` alongside `Mid_Price`, `HL_Range`, `Open_Position`, and `Open_Gap` lowers every Track B Variance Inflation Factor below **1.80**, compared to **81.93** on raw `Open`. We also confirm **`StandardScaler` outperforms `MinMaxScaler`** (`Test RMSE 15.82` vs `21.47`) and apply Log-Log `log1p` conditioning to reduce target skewness from `+1.26` to `+0.02`."

---

### Slide 7 — Track A: Contemporaneous Intra-Month Estimation (~35 seconds)
> "Slide 7 summarizes Track A, ranked strictly by **`TimeSeriesSplit` `CV_RMSE` inside training data**: **`Ridge_LogLog_Tuned`** wins CV (`CV_RMSE = 5.23`), achieving **Test RMSE = 15.86 rupees**, **MAE = 9.59 rupees**, **$R^2$ = 0.9847**, and **MAPE = 8.42%**. Tree ensembles failed CV (`36.06–37.49`) due to ceiling clamping. Again, because Track A uses same-month `High` and `Low`, it is strictly an estimation model—it cannot forecast future months ahead-of-time."

---

### Slide 8 — Held-Out Trajectories, Block Bootstrap CIs & Reload Sanity Checks (~35 seconds)
> "On Slide 8, we use **Moving Block Bootstrap (`block_size = 3`, 2,000 draws)** so confidence intervals preserve monthly autocorrelation: Track A `Ridge_LogLog_Tuned` yields a **MAPE 95% CI of 5.54% to 12.11%**, and Track C `Return_XGBoost_Tuned` yields an **RMSE CI of 19.72 to 60.76 rupees**. Reloading saved artifacts on held-out test examples produces consistent estimates (`14.04` rupees for Track A Nov-2020; `11.99` rupees for Track C Nov-2020)."

---

### Slide 9 — Track C: Genuine 1-Month-Ahead Causal Forecasting & Honest Verdict (~45 seconds)
> "Slide 9 shows **Track C**, our genuine 1-month-ahead forecasting experiment using strictly `t-1` through `t-12` history. While **`Return_XGBoost_Tuned`** marginally won training CV (`11.87` vs Naïve Persistence `12.04`) by predicting stationary log-returns, its held-out **Test RMSE of 41.35 rupees** (**MAE 25.41, MAPE 24.03%**) **lost to both Naïve Persistence (`39.35` rupees, MAE `24.24`, MAPE `23.03%`) and Walk-Forward `ARIMA(1,1,1)` (`39.12` rupees, MAPE `22.24%`)**.
>
> Even when we retrain ML models monthly in an **expanding walk-forward evaluation**, `WF_Return_XGBoost` (`40.76`), `WF_Return_Ridge` (`40.55`), and `WF_Level_XGBoost` (`39.17`, MAPE `28.23%`) do not beat persistence consistently. That is a crucial scientific conclusion: without exogenous news or governance features, historical prices approximate a random walk."

---

### Slide 10 — Model Explainability (~25 seconds)
> "On Slide 10, standardized weights, permutation importance, and SHAP confirm clear Track A intuition: `High` (**+73.69**) and `Low` (**+63.39**) anchor the monthly price range, while `Open` (**-52.96**) reflects intra-month candle direction, matching permutation importance (`High 142.82 > Low 120.51 > Open 100.36`)."

---

### Slide 11 — Conclusions, Proposed Monitoring & Research Scope (~35 seconds)
> "In summary:
> 1. Keep Track A estimation strictly separate from Track C ahead-of-month forecasting, and always retain Naïve Persistence and ARIMA as primary forecasting benchmarks.
> 2. When monitoring lagged `Prev_HL_Pct_Range` and `Return_Volatility_3M` at month start or running `(High_so_far - Low_so_far) / Low_so_far` mid-month, treat illustrative thresholds like `0.50` or a `15%` 3-month MAPE trigger strictly as **proposed starting points requiring out-of-sample backtesting and risk calibration**, not proven optimal rules.
> 3. Pair price models with regulatory and news sentiment feeds, noting that this project is a research prototype validated by 5 unit tests and ready for technical review. Thank you!"
