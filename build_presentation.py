"""Generate an executive 11-slide Insights PowerPoint deck for Yes Bank ML Project."""

from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


NAVY = RGBColor(11, 45, 92)
BLUE = RGBColor(21, 101, 192)
RED = RGBColor(178, 24, 43)
DARK = RGBColor(33, 37, 41)
MUTED = RGBColor(90, 98, 106)
LIGHT_BG = RGBColor(244, 247, 251)
WHITE = RGBColor(255, 255, 255)


def add_header(slide, title: str, subtitle: str = "") -> None:
    """Add a clean navy header banner and slide title."""
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(12.2), Inches(0.82))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(23)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(11.5)
        p2.font.color.rgb = RGBColor(200, 220, 245)


def add_bullets(slide, left: float, top: float, width: float, height: float, items: list[tuple[str, str]], font_size: int = 14) -> None:
    """Add formatted bold-lead bullet points."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        r1 = p.add_run()
        r1.text = f"• {lead}: " if lead else "• "
        r1.font.bold = True
        r1.font.size = Pt(font_size)
        r1.font.color.rgb = NAVY

        r2 = p.add_run()
        r2.text = body
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = DARK


def add_kpi_card(slide, left: float, top: float, width: float, height: float, metric: str, label: str, accent: RGBColor = BLUE) -> None:
    """Add a clean KPI metric card."""
    card = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = accent
    card.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.16), Inches(width - 0.24), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = metric
    p1.alignment = PP_ALIGN.CENTER
    p1.font.size = Pt(23)
    p1.font.bold = True
    p1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.text = label
    p2.alignment = PP_ALIGN.CENTER
    p2.font.size = Pt(11)
    p2.font.color.rgb = MUTED


def add_footer(slide, page_num: int) -> None:
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.3))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = f"Yes Bank Stock Closing Price Prediction | Regression & Time-Series ML Capstone          Slide {page_num}"
    p.font.size = Pt(9.5)
    p.font.color.rgb = MUTED


def build_deck(fig_dir: Path, out_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Cover Slide
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.8), Inches(11.5), Inches(4.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "YES BANK STOCK CLOSING PRICE PREDICTION"
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(14)
    p2.text = "Contemporaneous Estimation, Structural Break Analysis & Causal 1-Month Forecasting (Jul 2005 – Nov 2020)"
    p2.font.size = Pt(19)
    p2.font.color.rgb = RGBColor(175, 210, 248)

    p3 = tf.add_paragraph()
    p3.space_before = Pt(36)
    p3.text = "Executive Insights Deck  |  185 Monthly Records  |  CV-Selected Models  |  Block Bootstrap & SHAP"
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(220, 232, 245)

    # Slide 2: Business Context & Objectives
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Business Context & Project Objectives", "Separating intra-month estimation from genuine ahead-of-month forecasting across the 2018 crisis")
    add_kpi_card(s2, 0.55, 1.3, 2.9, 1.3, "185 Months", "Jul 2005 – Nov 2020\nZero Nulls, Zero Gaps")
    add_kpi_card(s2, 3.65, 1.3, 2.9, 1.3, "INR 404.00", "Peak High: Aug 2018\n(Peak Close: 367.90, Jul 2018)")
    add_kpi_card(s2, 6.75, 1.3, 2.9, 1.3, "-96.75%", "Peak-to-Trough Collapse\n(Close INR 11.95, Jul 2020)", RED)
    add_kpi_card(s2, 9.85, 1.3, 2.9, 1.3, "R² = 0.9847", "Track A Estimation (MAPE 8.42%)\nTrack C Forecast: R² = 0.8941")
    add_bullets(s2, 0.6, 2.9, 12.1, 4.0, [
        ("Business Context", "Since September 2018, Yes Bank experienced severe distress following RBI's refusal to extend co-founder Rana Kapoor's tenure amid fraud and NPA disclosures."),
        ("Strict Task Separation", "Tracks A/B evaluate contemporaneous estimation (Open_t, High_t, Low_t -> Close_t), whereas Track C performs genuine 1-month-ahead forecasting using strictly t-1..t-12 history."),
        ("Leakage-Free Selection", "All champion models are selected exclusively via TimeSeriesSplit (5-fold) CV_RMSE inside training data — never on the held-out test set."),
        ("Deliverables", "Modular src/ package, 20 UBM EDA charts, time-series HAC tests, 3 CV-selected joblib models, unit tests, and Colab-ready notebook."),
    ], font_size=14.5)
    add_footer(s2, 2)

    # Slide 3: Data Audit & Architecture
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Data Integrity Audit & End-to-End ML Architecture", "100% continuous monthly OHLC panel with strict chronological hygiene")
    add_bullets(s3, 0.6, 1.35, 5.8, 5.5, [
        ("Dataset Scope", "185 monthly records (Jul-2005 to Nov-2020) across 5 raw fields: Date, Open, High, Low, Close (INR)."),
        ("Zero Defects Verified", "0 missing values, 0 duplicate rows/dates, 0 non-positive prices, 0 missing month gaps, and 0 OHLC boundary violations."),
        ("Data Dictionary Fix", "Corrected template typos: prices represent monthly intervals (not daily) and Close is monthly closing price in INR."),
        ("Strict Chronological Split", "Train: Jul-2005 to Oct-2017 (148 rows, 80%). Test: Nov-2017 to Nov-2020 (37 rows, 20%) — spanning the Aug-18 high & 2018-20 crash."),
        ("CV-Only Model Selection", "Models are ranked solely by TimeSeriesSplit CV_RMSE on X_train; Moving Block Bootstrap (b=3) provides autocorrelation-aware CIs."),
    ], font_size=13.5)
    s3.shapes.add_picture(str(fig_dir / "01_closing_price_timeline.png"), Inches(6.55), Inches(1.3), width=Inches(6.25))
    s3.shapes.add_picture(str(fig_dir / "16b_underwater_drawdown.png"), Inches(6.55), Inches(4.05), width=Inches(6.25))
    add_footer(s3, 3)

    # Slide 4: Candlestick & Moving Averages
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Price Action & Trend Structure: Candlestick & Moving Averages", "Visualizing accumulation (2014-2018) and the post-September 2018 death cross")
    s4.shapes.add_picture(str(fig_dir / "02_monthly_candlestick.png"), Inches(0.45), Inches(1.25), width=Inches(6.15))
    s4.shapes.add_picture(str(fig_dir / "03_moving_averages.png"), Inches(6.75), Inches(1.25), width=Inches(6.15))
    add_bullets(s4, 0.55, 4.4, 12.2, 2.3, [
        ("Candlestick Signal", "Elongated bearish bodies & extreme wicks emerge in Sep 2018 (HL_Range = INR 183.85) and Apr 2019, marking panic liquidation."),
        ("Moving Average Regime", "3M MA crossed decisively below 6M and 12M MAs in late 2018, confirming a structural multi-year bear market."),
    ], font_size=14)
    add_footer(s4, 4)

    # Slide 5: Hypothesis Testing Results
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. Time-Series-Aware Hypothesis Testing (α = 0.05)", "Combining Newey-West HAC autocorrelation-robust tests with exploratory regime analysis")
    s5.shapes.add_picture(str(fig_dir / "08_prev_close_vs_next_open.png"), Inches(0.65), Inches(1.25), width=Inches(4.65))
    s5.shapes.add_picture(str(fig_dir / "10_crisis_regime_comparison.png"), Inches(5.85), Inches(1.35), width=Inches(6.95))
    add_bullets(s5, 0.55, 5.05, 12.2, 1.9, [
        ("H1 (Close[n] vs Open[n+1])", "Pearson r = 0.99995, Spearman ρ = 0.99981 (p ≈ 0) -> REJECT H0. Month openings track prior closes nearly 1-to-1."),
        ("H2 (HAC + Exploratory Regime Check)", "Newey-West HAC (maxlags=3) confirms negative return shift (-10.49 pp/mo, p=0.0118) & log-volatility jump (+0.879, p=7.97e-8), matching exploratory MWU (p=0.0058 & 1.35e-7) as regime-change evidence."),
        ("H3 (ADF Stationarity)", "Raw Close is non-stationary (p = 0.3291), whereas log-returns Δln(Close) are strongly stationary (ADF = -11.74, p = 1.29e-21)."),
    ], font_size=12)
    add_footer(s5, 5)

    # Slide 6: Multicollinearity & Target Conditioning
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. Feature Engineering: Resolving Multicollinearity & Target Skew", "Slashing max VIF from 81.93 to 2.14, comparing scalers, and normalizing target skew")
    s6.shapes.add_picture(str(fig_dir / "16_vif_multicollinearity.png"), Inches(0.45), Inches(1.3), width=Inches(6.25))
    s6.shapes.add_picture(str(fig_dir / "05_target_conditioning_log1p.png"), Inches(6.8), Inches(1.3), width=Inches(6.1))
    add_bullets(s6, 0.55, 4.15, 12.2, 2.7, [
        ("Multicollinearity (VIF)", "Raw Open (81.93), High (79.20), and Low (34.56) are highly collinear (r > 0.97). Track B decollinearized features reduce all VIFs < 2.15 (Lasso CV_RMSE 6.04, Test R² 0.9741)."),
        ("StandardScaler vs MinMaxScaler", "On Ridge(0.1), StandardScaler achieves Test RMSE INR 15.82 (R²=0.9848) vs MinMaxScaler RMSE INR 21.47 (R²=0.9719), avoiding penalty distortion on out-of-range test highs."),
        ("Log-Log Conditioning", "Raw Close spans 37x (INR 9.98–367.90, skew +1.26). Log1p(Close) yields skew +0.02; pairing log1p inputs + target preserves linearity across scales."),
    ], font_size=13)
    add_footer(s6, 6)

    # Slide 7: Track A Results (Contemporaneous OHLC Estimation)
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Track A: Contemporaneous OHLC Estimation (Selected Strictly by CV_RMSE)", "Log-Log Ridge wins TimeSeriesSplit CV inside training data and cuts test MAPE by 29%")
    s7.shapes.add_picture(str(fig_dir / "20_all_models_comparison.png"), Inches(0.45), Inches(1.3), width=Inches(7.35))
    add_bullets(s7, 7.95, 1.35, 4.95, 5.4, [
        ("CV Winner: Ridge_LogLog_Tuned", "CV_RMSE: 5.23 | Held-Out Test RMSE: INR 15.86 | MAE: INR 9.59 | R²: 0.9847 | MAPE: 8.42%."),
        ("Companion: Ridge_Tuned", "CV_RMSE: 5.34 | Held-Out Test RMSE: INR 15.82 | MAE: INR 9.78 | R²: 0.9848 | MAPE: 11.88%."),
        ("Why Trees Failed CV", "GradientBoosting (CV_RMSE 36.06), RandomForest (36.70), and XGBoost (37.49) cannot extrapolate smoothly above expanding-CV price highs."),
        ("Scope Note", "Track A estimates Close_t from same-month [Open_t, High_t, Low_t]; ahead-of-month forecasting is evaluated separately in Track C."),
    ], font_size=13)
    add_footer(s7, 7)

    # Slide 8: Actual vs Predicted & Block Bootstrap Diagnostics
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Held-Out Trajectories, Block Bootstrap CIs & Reload Sanity Checks", "Evaluating Track A Estimation & Track C Forecasting with autocorrelation-aware CIs")
    s8.shapes.add_picture(str(fig_dir / "21_final_actual_vs_predicted.png"), Inches(0.45), Inches(1.3), width=Inches(6.35))
    s8.shapes.add_picture(str(fig_dir / "22_residual_diagnostics.png"), Inches(6.95), Inches(1.3), width=Inches(5.95))
    add_bullets(s8, 0.55, 4.85, 12.2, 2.0, [
        ("Moving Block Bootstrap (b=3, 2,000 draws)", "Track A Ridge_LogLog_Tuned RMSE 95% CI: [8.79, 23.20], MAPE 95% CI: [5.54%, 12.11%]. Track C Return_XGBoost_Tuned RMSE CI: [19.72, 60.31]."),
        ("Held-Out Test Reload Sanity Check", "Track A predicts Nov-2020 at INR 14.04 (actual 14.67, error 0.63); Track C forecasts Nov-2020 from <=Oct-2020 history at INR 12.31 & forward Dec-2020 at INR 14.80."),
    ], font_size=13)
    add_footer(s8, 8)

    # Slide 9: Track C Genuine 1-Month-Ahead Causal Forecasting
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Track C: Genuine 1-Month-Ahead Causal Forecasting (CV-Selected)", "Predicting stationary log-returns fixes tree CV failure; exogenous fraud shocks limit pure price lags")
    s9.shapes.add_picture(str(fig_dir / "19_model3_boosting_trackA_vs_trackC.png"), Inches(0.45), Inches(1.3), width=Inches(7.35))
    add_bullets(s9, 7.95, 1.35, 4.95, 5.4, [
        ("CV Winner: Return_XGBoost_Tuned", "Predicting ln(Close_t / Prev_Close) wins strict CV_RMSE (11.90, beating Naive Persistence 12.04 & Lasso 12.38). Held-Out Test: RMSE INR 41.09, MAE 25.37, R² 0.8941, MAPE 24.14%."),
        ("Post-Hoc Benchmarks (Diagnostic Only)", "Rolling ARIMA(1,1,1) scored Test RMSE INR 39.12 (R² 0.9040); Naive Persistence INR 39.35; raw XGBoost_Baseline INR 37.12 (failed CV at 54.26)."),
        ("Deployable Artifact", "Saved separately as models/best_yes_bank_forecast_model.joblib with forecast_next_month_close() inference helper."),
    ], font_size=12.5)
    add_footer(s9, 9)

    # Slide 10: Model Explainability (SHAP & Coefficients)
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. Model Explainability: Standardized Coefficients, Permutation & SHAP", "Transparent financial intuition behind Track A closing price estimation")
    s10.shapes.add_picture(str(fig_dir / "23_explainability_coef_and_shap.png"), Inches(0.45), Inches(1.3), width=Inches(7.1))
    s10.shapes.add_picture(str(fig_dir / "24_shap_summary_beeswarm.png"), Inches(7.7), Inches(1.3), width=Inches(5.2))
    add_bullets(s10, 0.55, 5.0, 12.2, 1.9, [
        ("Financial Logic of Weights", "High (+73.69 INR/SD) & Low (+63.39 INR/SD) anchor the monthly price envelope, while negative Open (-52.96 INR/SD) captures intra-month bearish vs. bullish candle direction."),
        ("Permutation Importance", "Shuffling held-out test features confirms ranking: High (142.82 RMSE impact) > Low (120.51) > Open (100.36)."),
    ], font_size=13)
    add_footer(s10, 10)

    # Slide 11: Practical Recommendations
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "10. Practical Business Recommendations & Production Operationalization", "Actionable workflow separating estimation, ahead-of-month forecasting, and live risk alerts")
    add_bullets(s11, 0.6, 1.35, 12.1, 5.5, [
        ("1. Separate Production Endpoints by Information Availability", "Run Track C (best_yes_bank_forecast_model.joblib) at month start for genuine 1-month-ahead forecasting; run Track A (best_yes_bank_loglog_model.joblib) for intra-month closing valuation once [Open, High, Low] form."),
        ("2. Operationalize Volatility Triggers Without Look-Ahead", "At month start, monitor lagged Prev_HL_Pct_Range & Volatility_3M; during an active month, monitor live running (High_so_far - Low_so_far) / Low_so_far and alert risk desks when > 0.50."),
        ("3. Pair Lag Models with Governance & News Sentiment Feeds", "Pure historical prices cannot anticipate sudden fraud shocks (Sep-18 -46.6%); couple Track C forecasts with RBI regulatory alerts, NPA divergence trackers, and news NLP sentiment."),
        ("4. Enforce Chronological Retraining & MLOps Monitoring", "Retrain monthly on expanding chronological windows using strict CV_RMSE selection and trigger model recalibration whenever rolling 3-month MAPE exceeds 15%."),
    ], font_size=14)
    add_footer(s11, 11)

    prs.save(out_path)
    print(f"Saved executive PPTX ({len(prs.slides)} slides) to {out_path.resolve()}")


if __name__ == "__main__":
    build_deck(Path("outputs/figures"), Path("Yes_Bank_Stock_Price_Prediction_Insights.pptx"))
