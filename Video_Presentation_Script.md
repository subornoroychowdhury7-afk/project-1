# Yes Bank Stock Closing Price Prediction — Video Presentation Script

**Target Duration:** ~6 minutes  
**Aligned Deck:** `Yes_Bank_Stock_Price_Prediction_Insights.pptx` (11 Slides)  
**Delivery Tips for Maximum Rubric Score (25/25):** Speak steadily at ~135–145 words per minute, pause briefly at slide transitions, and walk directly through the visual charts on each slide.

---

### Slide 1 — Title Slide (~25 seconds)
> "Hello everyone. Today, I will walk you through my end-to-end machine learning project on **Yes Bank Stock Closing Price Prediction**. In this project, we analyze over 15 years of Yes Bank's monthly OHLC stock data—from July 2005 through November 2020—to build, tune, explain, and deploy a leakage-free regression pipeline, while rigorously testing how predictive models behave during the 2018 Rana Kapoor governance crisis."

---

### Slide 2 — Business Context & Project Objectives (~35 seconds)
> "Let's begin with the business context. Yes Bank grew rapidly from its 2005 listing to reach an all-time monthly high of **404 rupees** in August 2018. However, in **September 2018**, after the RBI declined to extend co-founder Rana Kapoor's tenure amid fraud and NPA disclosures, the stock lost **96.8% of its value**, bottoming out at **11.95 rupees** in July 2020.
>
> Our primary objective is twofold: first, to accurately predict the monthly closing price using intra-month trading features and strictly causal historical indicators; and second, to evaluate whether time-series and machine learning models can handle sudden corporate-governance shocks."

---

### Slide 3 — Data Integrity Audit & ML Architecture (~35 seconds)
> "Before modeling, we built a modular Python pipeline under `src/` and ran a comprehensive data audit. Across all **185 monthly observations**, we verified **zero missing values**, **zero duplicate records**, **zero missing month gaps**, and **zero OHLC boundary violations**. We also corrected a minor data-dictionary typo in the project brief, confirming all prices represent monthly INR intervals.
>
> Crucially, because financial data is sequential, we avoided random shuffling. We enforced a strict **80/20 chronological split**: training on **July 2005 to October 2017** (148 months) and testing out-of-sample on **November 2017 to November 2020** (37 months)—a demanding test window covering both the 2018 peak and the subsequent collapse. All scalers and `TimeSeriesSplit` cross-validation folds were fitted exclusively on training data."

---

### Slide 4 — Price Action & Trend Structure (~30 seconds)
> "On Slide 4, we inspect the **monthly candlestick chart** and **3-, 6-, and 12-month moving averages**, as outlined in the project architecture. During the 2014 to mid-2018 rally, bullish green candles stayed consistently above all three moving averages. Starting in September 2018, elongated red candles with wide wicks appear—most notably a **183.85-rupee** high-low swing in September 2018—and the 3-month moving average crosses decisively below the 6- and 12-month averages, confirming a structural bear market."

---

### Slide 5 — Statistical Hypothesis Testing (~40 seconds)
> "Next, we tested three formal hypotheses at the 5% significance level:
> 1. First, addressing the architecture question on whether month *n*'s close correlates with month *n+1*'s open: both Pearson (*r* = 0.99995) and Spearman (*ρ* = 0.99981) return *p*-values near zero, confirming near one-to-one continuity.
> 2. Second, testing the impact of the September 2018 crisis: a two-sided Mann-Whitney *U* test shows median monthly returns dropped from **+2.85% pre-crisis** to **-8.49% post-crisis** (*p* = 0.0058), while relative intra-month volatility more than quadrupled from **0.242 to 1.056** (*p* = 1.35 × 10⁻⁷).
> 3. Third, an Augmented Dickey-Fuller test confirms raw closing prices are non-stationary (*p* = 0.3291), whereas log-returns are strongly stationary (*p* = 1.29 × 10⁻²¹)."

---

### Slide 6 — Feature Engineering: Multicollinearity & Target Conditioning (~35 seconds)
> "In exploratory analysis, we found severe multicollinearity among raw `Open`, `High`, and `Low` prices, with Variance Inflation Factors ranging from **34.56 to 81.93**. To address this, we engineered a decollinearized feature set—using `Mid_Price`, `HL_Range`, `Open_Position`, `Open_Gap`, and 3-month trailing volatility—which reduced every single VIF below **2.15**.
>
> Additionally, because `Close` spans a 37-fold range from 9.98 to 367.90 rupees with skewness of **+1.26**, we tested **Log-Log Target Conditioning** via `log1p`. This reduced target skewness to **+0.02** and stabilized percentage errors across both high-price and penny-stock regimes."

---

### Slide 7 — Model Benchmark: Track A (OHLC Regression) (~40 seconds)
> "Slide 7 summarizes our chronological out-of-sample benchmark on Track A. Regularized linear models decisively outperformed tree-based ensembles:
> - **`Ridge_Tuned`** achieved the lowest absolute error with a **Test RMSE of 15.82 rupees**, **MAE of 9.78 rupees**, and **$R^2$ of 0.9848**.
> - **`Ridge_LogLog_Tuned`** matched that $R^2$ at **0.9847** while delivering the **lowest MAE (9.59 rupees)** and cutting **Test MAPE by 29% relatively—from 11.88% down to 8.42%**.
>
> Why did Gradient Boosting (RMSE 20.78), Random Forest (21.44), and XGBoost (27.47) trail behind? Because decision trees cannot extrapolate smoothly above the maximum target seen in training—361.96 rupees—and therefore hit an artificial ceiling during the 2018 peak."

---

### Slide 8 — Out-of-Sample Trajectory & Residual Diagnostics (~30 seconds)
> "On Slide 8, we see how closely both `Ridge_Tuned` and `Ridge_LogLog_Tuned` track the actual closing trajectory across the entire 37-month test window—from the 367.90-rupee peak down to the 12-rupee recovery floor. Using 1,000 bootstrap resamples, `Ridge_LogLog_Tuned` achieves a remarkably tight **95% MAPE confidence interval of 5.64% to 11.55%**. On our deployment sanity check for July to November 2020, predictions align within **0.44 to 0.70 rupees** of actual closing prices in September through November 2020."

---

### Slide 9 — Track C: Purely Causal 1-Month-Ahead Forecasting (~35 seconds)
> "To directly answer whether classical time-series models or ML lag models can forecast through fraud shocks, we built **Track C**, which removes current-month `Open`, `High`, and `Low` and uses only `t-1` through `t-12` historical lags and moving averages. Here, **`XGBoost`** leads with a **Test RMSE of 37.12 rupees** ($R^2$ = 0.9136; tuned 37.85), outperforming both a **rolling 1-step `ARIMA(1,1,1)` model (RMSE 39.12 rupees)** and the naive persistence baseline (`Close_{t-1}`, RMSE 39.35). However, the jump in error from 15.82 to 37.12 rupees proves an essential domain truth: sudden corporate-governance shocks—like the 46.6% single-month drop in September 2018—are exogenous events that historical prices alone cannot anticipate."

---

### Slide 10 — Model Explainability (~30 seconds)
> "For transparency, Slide 10 presents standardized coefficients, permutation importance, and SHAP attributions for `Ridge_Tuned`. `High` (**+73.69** per standard deviation) and `Low` (**+63.39**) anchor the monthly price envelope, while `Open` (**-52.96**) captures intra-month candle direction: for a fixed High-Low range, a higher opening price signals intra-month selling pressure, pulling the predicted close nearer to the low. Permutation importance confirms `High` (142.82), `Low` (120.51), and `Open` (100.36) as the top drivers."

---

### Slide 11 — Practical Recommendations & Conclusion (~30 seconds)
> "In conclusion, I recommend four practical actions for production deployment:
> 1. Deploy **`Ridge_LogLog_Tuned`** alongside `Ridge_Tuned` so percentage accuracy stays tight (`8.42% MAPE`) even during low-price recovery regimes.
> 2. Pair price-based ML models with external governance and news-sentiment NLP signals rather than relying solely on lagged prices.
> 3. Monitor relative intra-month volatility `(High - Low) / Low` as an early-warning trigger whenever it exceeds `0.50`.
> 4. Retrain monthly on rolling chronological windows via our serialized `joblib` pipeline with automated drift alerts.
>
> Thank you for your time and attention."
