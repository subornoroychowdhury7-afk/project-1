"""Generate an executive 12-slide Insights PowerPoint deck leading with Naive-baseline comparisons."""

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
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE

    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(11.5)
        p2.font.color.rgb = RGBColor(200, 220, 245)


def add_bullets(slide, left: float, top: float, width: float, height: float, items: list[tuple[str, str]], font_size: int = 13.5) -> None:
    """Add formatted bold-lead bullet points."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(7)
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

    tb = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.12), Inches(width - 0.24), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = metric
    p1.alignment = PP_ALIGN.CENTER
    p1.font.size = Pt(21.5)
    p1.font.bold = True
    p1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.text = label
    p2.alignment = PP_ALIGN.CENTER
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = MUTED


def add_footer(slide, page_num: int) -> None:
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(7.12), Inches(12.2), Inches(0.3))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = f"Yes Bank ML Research Prototype | Regression, Walk-Forward Forecasting & Streamlit App          Slide {page_num}"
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

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.7), Inches(11.5), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "YES BANK STOCK CLOSING PRICE PREDICTION"
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = WHITE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(14)
    p2.text = "Leading with Naive-Baseline Benchmarking: 1-Month Causal Forecasting vs. Intra-Month OHLC Estimation"
    p2.font.size = Pt(18.5)
    p2.font.color.rgb = RGBColor(175, 210, 248)

    p3 = tf.add_paragraph()
    p3.space_before = Pt(34)
    p3.text = "Research Prototype (Jul 2005 – Nov 2020)  |  Streamlit Predictor (app.py)  |  Pinned Deps  |  7/7 Unit Tests"
    p3.font.size = Pt(13.5)
    p3.font.color.rgb = RGBColor(220, 232, 245)

    # Slide 2: EXECUTIVE LEAD — Naive Persistence Baseline vs. ML Models
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Executive Verdict: Naive Persistence Baseline vs. ML Models", "Leading with held-out 1-month-ahead forecasting truth (Jan 2018 – Nov 2020) before any complexity claims")
    add_kpi_card(s2, 0.55, 1.18, 2.9, 1.18, "INR 39.35", "Naive Persistence (Close_{t-1})\nMAE: 24.24 | MAPE: 23.03% (Baseline)")
    add_kpi_card(s2, 3.65, 1.18, 2.9, 1.18, "INR 41.35", "CV-Selected Return_XGBoost_Tuned\nMAE: 25.41 | MAPE: 24.03% (Trails Naive)", RED)
    add_kpi_card(s2, 6.75, 1.18, 2.9, 1.18, "INR 39.12", "Walk-Forward ARIMA(1,1,1)\nMAE: 24.57 | MAPE: 22.24% (Lowest RMSE)")
    add_kpi_card(s2, 9.85, 1.18, 2.9, 1.18, "R² = 0.9847", "Track A Estimation ONLY (Not Forecast)\nRMSE: 15.86 | Needs Month High_t, Low_t")
    s2.shapes.add_picture(str(fig_dir / "25_naive_baseline_vs_ml_hero.png"), Inches(1.25), Inches(2.46), width=Inches(10.8))
    add_bullets(s2, 0.55, 6.26, 12.2, 0.85, [
        ("Headline Benchmark Finding", "CV-selected Return_XGBoost_Tuned (INR 41.35) does not beat Naive Persistence (INR 39.35) on the fixed test period, and no ML approach wins across all walk-forward metrics (WF_ARIMA leads RMSE/MAPE; Naive leads MAE; Track A R²=0.9847 is intra-month estimation only)."),
    ], font_size=11.5)
    add_footer(s2, 2)

    # Slide 3: Track C Deep-Dive (Selected, Non-Selected Baselines & Walk-Forward)
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Track C Benchmark Scorecard: Fixed CV vs. Expanding Walk-Forward", "Full transparency across CV-selected ML, non-selected baselines (XGBoost_Baseline), Naive Persistence & ARIMA")
    s3.shapes.add_picture(str(fig_dir / "19_model3_boosting_trackA_vs_trackC.png"), Inches(0.45), Inches(1.3), width=Inches(7.35))
    add_bullets(s3, 7.95, 1.35, 4.95, 5.4, [
        ("CV-Selected vs. Naive (Fixed Split)", "Return_XGBoost_Tuned (CV 11.87 -> Test RMSE INR 41.35, MAE 25.41, MAPE 24.03%) trails Naive Persistence (RMSE 39.35, MAE 24.24, MAPE 23.03%)."),
        ("Non-Selected Fixed Baselines", "Return_Lasso_Tuned: RMSE 40.80 (CV 11.95). XGBoost_Baseline: Test RMSE 37.95 & MAE 23.40, but worst training CV_RMSE (54.54) & worse MAPE (26.26%)."),
        ("Walk-Forward Metric Trade-Offs", "WF_ARIMA(1,1,1) leads RMSE (39.12) & MAPE (22.24%); Naive leads MAE (24.24); WF_Level_XGBoost (RMSE 39.17) loses on MAE (25.75) & MAPE (28.23%)."),
        ("Consistent Conclusion", "No ML model demonstrates a repeatable advantage over persistence/ARIMA without exogenous news or governance signals."),
    ], font_size=12)
    add_footer(s3, 3)

    # Slide 4: Business Context, Provenance & Interactive Web App
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Business Context, Provenance & Streamlit Predictor App (app.py)", "Research prototype combining interactive prediction, pinned dependencies, and strict task boundaries")
    add_kpi_card(s4, 0.55, 1.3, 2.9, 1.3, "185 Months", "Jul 2005 – Nov 2020\nNSE Monthly OHLC Data")
    add_kpi_card(s4, 3.65, 1.3, 2.9, 1.3, "INR 404.00", "Peak High: Aug 2018\n(Peak Close: 367.90, Jul 2018)")
    add_kpi_card(s4, 6.75, 1.3, 2.9, 1.3, "-96.75%", "Peak-to-Trough Collapse\n(Close INR 11.95, Jul 2020)", RED)
    add_kpi_card(s4, 9.85, 1.3, 2.9, 1.3, "app.py + 7/7", "Interactive Streamlit UI\nPinned xgboost & streamlit")
    add_bullets(s4, 0.6, 2.88, 12.1, 4.0, [
        ("Interactive Streamlit Predictor (app.py)", "Wraps saved Track C (1-month causal forecast vs. Naive Persistence + custom CSV upload) and Track A (intra-month fair-value estimator) bundles into a tested web app (`streamlit run app.py`)."),
        ("Pinned Reproducible Environment", "Clean UTF-8 requirements.txt explicitly pins xgboost==3.4.1, streamlit==1.68.0, shap==0.54.1, scikit-learn==1.9.1, statsmodels==0.15.0, and python-pptx==1.0.2 so tests run anywhere."),
        ("Dataset Provenance & Scope", "185 historical monthly Yes Bank OHLC rows from project materials. Explicitly scoped as an evaluation research prototype, not a live financial service."),
        ("Estimation vs. Forecasting", "Track A/B require same-month [Open_t, High_t, Low_t]; only Track C evaluates genuine ahead-of-month prediction from t-1..t-12 history."),
    ], font_size=13.5)
    add_footer(s4, 4)

    # Slide 5: Data Audit & Architecture
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. Fail-Fast Data Audit & Chronological ML Architecture", "100% continuous monthly OHLC panel with strict validation enforcement")
    add_bullets(s5, 0.6, 1.35, 5.8, 5.5, [
        ("Fail-Fast Validation (strict=True)", "load_yesbank_data() raises ValueError immediately on any null, duplicate date, non-positive price, OHLC violation, or monthly gap before training starts."),
        ("Zero Defects Verified", "185 rows (Jul-05 – Nov-20): 0 nulls, 0 duplicates, 0 missing month gaps, and 0 OHLC violations; template data-dictionary typos documented."),
        ("Training-Inference Parity", "build_next_month_feature_row() shares engineer_features() directly—verified to 1e-12 precision in unit tests with no future leakage."),
        ("Strict Chronological Split", "Train: Jul-2005 to Oct-2017 (148 rows, 80%). Held-Out Test: Nov-2017 to Nov-2020 (37 rows, 20%) spanning the 2018 high and crash."),
        ("Time-Series Diagnostics", "Moving Block Bootstrap (b=3) CIs, Newey-West HAC tests, and Expanding Walk-Forward evaluation."),
    ], font_size=13)
    s5.shapes.add_picture(str(fig_dir / "01_closing_price_timeline.png"), Inches(6.55), Inches(1.3), width=Inches(6.25))
    s5.shapes.add_picture(str(fig_dir / "16b_underwater_drawdown.png"), Inches(6.55), Inches(4.05), width=Inches(6.25))
    add_footer(s5, 5)

    # Slide 6: Candlestick & Moving Averages
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. Price Action & Trend Structure: Candlestick & Moving Averages", "Visualizing accumulation (2014-2018) and the post-September 2018 death cross")
    s6.shapes.add_picture(str(fig_dir / "02_monthly_candlestick.png"), Inches(0.45), Inches(1.25), width=Inches(6.15))
    s6.shapes.add_picture(str(fig_dir / "03_moving_averages.png"), Inches(6.75), Inches(1.25), width=Inches(6.15))
    add_bullets(s6, 0.55, 4.4, 12.2, 2.3, [
        ("Candlestick Signal", "Elongated bearish bodies & extreme wicks emerge in Sep 2018 (HL_Range = INR 183.85) and Apr 2019, marking panic liquidation."),
        ("Moving Average Regime", "3M MA crossed decisively below 6M and 12M MAs in late 2018, confirming a structural multi-year bear market."),
    ], font_size=14)
    add_footer(s6, 6)

    # Slide 7: Hypothesis Testing Results
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Time-Series-Aware Hypothesis Testing (α = 0.05)", "Stationary H1 opening-gap/return continuity + Newey-West HAC regime inference")
    s7.shapes.add_picture(str(fig_dir / "08_prev_close_vs_next_open.png"), Inches(0.65), Inches(1.25), width=Inches(4.65))
    s7.shapes.add_picture(str(fig_dir / "10_crisis_regime_comparison.png"), Inches(5.85), Inches(1.35), width=Inches(6.95))
    add_bullets(s7, 0.55, 5.05, 12.2, 1.9, [
        ("H1 (Close[n] vs Open[n+1])", "Descriptive level continuity: r=0.99995, ρ=0.99981 (i.i.d. level p-values omitted). Stationary Open_Return~Prev_Close_Return HAC t=155.2, Block-Boot r CI [0.992, 0.997], Block-Perm p=0.0005; Open_Gap std=1.24% (ADF p=1.49e-18)."),
        ("H2 (HAC + Exploratory Regime Check)", "Newey-West HAC (maxlags=3) confirms negative return shift (-10.49 pp/mo, p=0.0118) & log-volatility jump (+0.879, p=7.97e-8), matching exploratory MWU (p=0.0058 & 1.35e-7) as exploratory regime evidence."),
        ("H3 (ADF Stationarity)", "Raw Close is non-stationary (p = 0.3291), whereas log-returns Δln(Close) are strongly stationary (ADF = -11.74, p = 1.29e-21)."),
    ], font_size=12)
    add_footer(s7, 7)

    # Slide 8: Multicollinearity & Target Conditioning
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Feature Engineering: Return Volatility, Multicollinearity & Conditioning", "Separating Return_Volatility_3M from Close_Level_Std_3M and cutting max VIF from 81.93 to 1.79")
    s8.shapes.add_picture(str(fig_dir / "16_vif_multicollinearity.png"), Inches(0.45), Inches(1.3), width=Inches(6.25))
    s8.shapes.add_picture(str(fig_dir / "05_target_conditioning_log1p.png"), Inches(6.8), Inches(1.3), width=Inches(6.1))
    add_bullets(s8, 0.55, 4.15, 12.2, 2.7, [
        ("Corrected Volatility & VIF < 1.80", "Separated Close_Level_Std_3M (INR level std) from true Return_Volatility_3M (% return std). Track B decollinearized set reduces every VIF < 1.80 (Lasso CV_RMSE 6.02, Test R² 0.9736)."),
        ("StandardScaler vs MinMaxScaler", "On Ridge(0.1), StandardScaler achieves Test RMSE INR 15.82 (R²=0.9848) vs MinMaxScaler RMSE INR 21.47 (R²=0.9719), avoiding penalty distortion on out-of-range test highs."),
        ("Log-Log Conditioning", "Raw Close spans 37x (INR 9.98–367.90, skew +1.26). Log1p(Close) yields skew +0.02; pairing log1p inputs + target preserves linearity across scales."),
    ], font_size=13)
    add_footer(s8, 8)

    # Slide 9: Track A Results (Contemporaneous Estimation Only)
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Track A: Contemporaneous Intra-Month Estimation (Not Future Forecasting)", "Log-Log Ridge wins TimeSeriesSplit CV; High_t and Low_t are only realized at month-end")
    s9.shapes.add_picture(str(fig_dir / "20_all_models_comparison.png"), Inches(0.45), Inches(1.3), width=Inches(7.35))
    add_bullets(s9, 7.95, 1.35, 4.95, 5.4, [
        ("CV Winner: Ridge_LogLog_Tuned", "CV_RMSE: 5.23 | Held-Out Test RMSE: INR 15.86 | MAE: INR 9.59 | R²: 0.9847 | MAPE: 8.42%."),
        ("Companion: Ridge_Tuned", "CV_RMSE: 5.34 | Held-Out Test RMSE: INR 15.82 | MAE: INR 9.78 | R²: 0.9848 | MAPE: 11.88%."),
        ("Why Trees Failed CV", "GradientBoosting (CV_RMSE 36.06), RandomForest (36.70), and XGBoost (37.49) cannot extrapolate smoothly above expanding-CV price highs."),
        ("Critical Scope Caveat", "Track A estimates Close_t from same-month [Open_t, High_t, Low_t]. It CANNOT forecast next month ahead-of-time."),
    ], font_size=13)
    add_footer(s9, 9)

    # Slide 10: Actual vs Predicted & Block Bootstrap Diagnostics
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. Held-Out Trajectories, Block Bootstrap CIs & Reload Sanity Checks", "Tracking Track A Estimation & Track C Forecasting with autocorrelation-aware CIs")
    s10.shapes.add_picture(str(fig_dir / "21_final_actual_vs_predicted.png"), Inches(0.45), Inches(1.3), width=Inches(6.35))
    s10.shapes.add_picture(str(fig_dir / "22_residual_diagnostics.png"), Inches(6.95), Inches(1.3), width=Inches(5.95))
    add_bullets(s10, 0.55, 4.85, 12.2, 2.0, [
        ("Moving Block Bootstrap (b=3, 2,000 draws)", "Track A Ridge_LogLog_Tuned RMSE CI: [8.79, 23.20], MAPE CI: [5.54%, 12.11%]. Track C Return_XGBoost_Tuned RMSE CI: [19.72, 60.76], MAPE CI: [16.62%, 32.50%]."),
        ("Held-Out Test Reload Sanity Check", "Track A estimates Nov-2020 at INR 14.04 (actual 14.67); Track C forecasts Nov-2020 from <=Oct-2020 history at INR 11.99 & Dec-2020 at INR 14.52."),
    ], font_size=12.5)
    add_footer(s10, 10)

    # Slide 11: Model Explainability (SHAP & Coefficients)
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "10. Model Explainability: Standardized Coefficients, Permutation & SHAP", "Transparent financial intuition behind Track A closing price estimation")
    s11.shapes.add_picture(str(fig_dir / "23_explainability_coef_and_shap.png"), Inches(0.45), Inches(1.3), width=Inches(7.1))
    s11.shapes.add_picture(str(fig_dir / "24_shap_summary_beeswarm.png"), Inches(7.7), Inches(1.3), width=Inches(5.2))
    add_bullets(s11, 0.55, 5.0, 12.2, 1.9, [
        ("Financial Logic of Weights", "High (+73.69 INR/SD) & Low (+63.39 INR/SD) anchor the monthly price envelope, while negative Open (-52.96 INR/SD) captures intra-month bearish vs. bullish candle direction."),
        ("Permutation Importance", "Shuffling held-out test features confirms ranking: High (142.82 RMSE impact) > Low (120.51) > Open (100.36)."),
    ], font_size=13)
    add_footer(s11, 11)

    # Slide 12: Proposed Recommendations & Research Prototype Caveats
    s12 = prs.slides.add_slide(blank)
    add_header(s12, "11. Conclusions, Proposed Monitoring & Research Prototype Limitations", "Honest takeaways for banking risk teams and required calibration before operational use")
    add_bullets(s12, 0.6, 1.35, 12.1, 5.5, [
        ("1. Separate Estimation from Forecasting & Keep Naive/ARIMA Baselines", "Use Track A solely for post-close/intra-month fair-value diagnostics; benchmark any Track C ML forecaster strictly against Naive Persistence & ARIMA."),
        ("2. Operationalize Volatility Signals With Calibration (Unvalidated Heuristic Starting Points)", "Track lagged Prev_HL_Pct_Range & Return_Volatility_3M at month start and running (High_so_far - Low_so_far)/Low_so_far mid-month. Illustrative thresholds (0.50 range ratio, 15% 3M MAPE drift) require backtesting & risk calibration—not proven optimal rules."),
        ("3. Pair Historical Prices with Exogenous Governance & News Signals", "Pure historical prices cannot foresee sudden corporate shocks (Sep-18 -46.6%); integrate RBI regulatory filings and news NLP sentiment."),
        ("4. Interactive Predictor & Verified Reproducibility", "Delivered as a tested Streamlit web app (app.py) with pinned requirements (xgboost==3.4.1, streamlit==1.68.0), 7/7 unit tests, and full execution log (outputs/reproducibility_log.txt)."),
    ], font_size=13.5)
    add_footer(s12, 12)

    prs.save(out_path)
    print(f"Saved executive PPTX ({len(prs.slides)} slides) to {out_path.resolve()}")


if __name__ == "__main__":
    build_deck(Path("outputs/figures"), Path("Yes_Bank_Stock_Price_Prediction_Insights.pptx"))
