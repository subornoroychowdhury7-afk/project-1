"""Visualization utilities following the UBM (Univariate, Bivariate, Multivariate) rule."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle


def set_plot_style() -> None:
    """Apply consistent executive styling to all matplotlib/seaborn figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 200,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.fontsize": 9.5,
        }
    )


def plot_monthly_candlestick(
    df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot monthly OHLC candlestick chart with key 2018-2020 crisis annotations."""
    fig, ax = plt.subplots(figsize=(14, 6))
    dates_num = mdates.date2num(df["Date"])
    width = 20  # ~20 days wide per monthly candle

    for d_num, o, h, l, c in zip(
        dates_num, df["Open"], df["High"], df["Low"], df["Close"]
    ):
        color = "#1b9e77" if c >= o else "#d95f02"
        ax.plot([d_num, d_num], [l, h], color=color, linewidth=1.1, zorder=2)
        body_low = min(o, c)
        body_h = max(abs(c - o), 0.5)
        rect = Rectangle(
            (d_num - width / 2, body_low),
            width,
            body_h,
            facecolor=color,
            edgecolor=color,
            alpha=0.85,
            zorder=3,
        )
        ax.add_patch(rect)

    # Annotate key structural milestones
    ax.axvline(
        mdates.date2num(pd.Timestamp("2018-09-01")),
        color="#b2182b",
        linestyle="--",
        linewidth=1.5,
        label="Sep 2018: RBI halts Rana Kapoor extension",
    )
    ax.axvline(
        mdates.date2num(pd.Timestamp("2020-03-01")),
        color="#542788",
        linestyle=":",
        linewidth=1.5,
        label="Mar 2020: RBI moratorium & reconstruction",
    )

    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("Yes Bank Monthly OHLC Candlestick Chart (Jul 2005 - Nov 2020)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Stock Price (INR)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_moving_averages(
    df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot Close price overlaid with 3-, 6-, and 12-month moving averages."""
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.plot(df["Date"], df["Close"], label="Monthly Close", color="#1f78b4", linewidth=2.0)
    ax.plot(
        df["Date"],
        df["Close"].rolling(3).mean(),
        label="3-Month MA",
        color="#33a02c",
        linestyle="--",
        linewidth=1.5,
    )
    ax.plot(
        df["Date"],
        df["Close"].rolling(6).mean(),
        label="6-Month MA",
        color="#ff7f00",
        linestyle="-.",
        linewidth=1.5,
    )
    ax.plot(
        df["Date"],
        df["Close"].rolling(12).mean(),
        label="12-Month MA",
        color="#6a3d9a",
        linewidth=1.7,
    )
    ax.axvline(pd.Timestamp("2018-09-01"), color="#b2182b", linestyle="--", alpha=0.8)
    ax.text(
        pd.Timestamp("2018-10-15"),
        df["Close"].max() * 0.9,
        "2018 Fraud Crisis\nStructural Break",
        color="#b2182b",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.set_title("Yes Bank Closing Price & Moving Averages (3M, 6M, 12M)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (INR)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_actual_vs_predicted(
    dates: pd.Series,
    y_true: pd.Series,
    predictions: Dict[str, np.ndarray],
    title: str = "Test Set: Actual vs Predicted Monthly Closing Price",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot chronological Actual vs Predicted trajectories for top models."""
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(dates, y_true, label="Actual Close", color="#111111", linewidth=2.5, marker="o", markersize=4)
    palette = ["#1f78b4", "#e31a1c", "#33a02c", "#ff7f00", "#6a3d9a"]
    for idx, (name, preds) in enumerate(predictions.items()):
        ax.plot(
            dates,
            preds,
            label=name,
            linestyle="--",
            linewidth=1.8,
            color=palette[idx % len(palette)],
        )
    ax.set_title(title)
    ax.set_xlabel("Test Period Month")
    ax.set_ylabel("Closing Price (INR)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_naive_baseline_hero(
    res_c: pd.DataFrame,
    wf_df: pd.DataFrame,
    naive_metrics: Dict[str, float],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Create a 2-panel comparison leading with Naive Persistence vs. Track C models."""
    def _lookup_fixed(model_name: str) -> tuple[float, float]:
        row = res_c.loc[res_c["Model"] == model_name].iloc[0]
        return float(row["Test_RMSE"]), float(row["Test_MAPE_Pct"])

    def _lookup_wf(prefix: str) -> tuple[float, float]:
        row = wf_df.loc[wf_df["Model"].str.startswith(prefix)].iloc[0]
        return float(row["WF_RMSE"]), float(row["WF_MAPE_Pct"])

    rx_rmse, rx_mape = _lookup_fixed("Return_XGBoost_Tuned")
    rl_rmse, rl_mape = _lookup_fixed("Return_Lasso_Tuned")
    xb_rmse, xb_mape = _lookup_fixed("XGBoost_Baseline")
    ar_rmse, ar_mape = _lookup_wf("WF_ARIMA")
    wfl_rmse, wfl_mape = _lookup_wf("WF_Level_XGBoost")
    naive_rmse = float(naive_metrics["RMSE"])
    naive_mape = float(naive_metrics["MAPE_Pct"])

    rows = [
        ("WF_ARIMA(1,1,1) [Walk-Fwd]", ar_rmse, ar_mape, "#1b9e77"),
        ("Naive Persistence (Close t-1)", naive_rmse, naive_mape, "#d95f02"),
        ("Return_XGBoost_Tuned [CV Winner]", rx_rmse, rx_mape, "#7570b3"),
        ("Return_Lasso_Tuned [Fixed]", rl_rmse, rl_mape, "#66a61e"),
        ("WF_Level_XGBoost [Walk-Fwd]", wfl_rmse, wfl_mape, "#386cb0"),
        ("XGBoost_Baseline [Non-Sel, CV 54.5]", xb_rmse, xb_mape, "#808080"),
    ]
    comp_df = pd.DataFrame(rows, columns=["Model", "RMSE_INR", "MAPE_Pct", "Color"])

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), sharey=True)
    y_pos = np.arange(len(comp_df))
    txt_bbox = {"facecolor": "white", "alpha": 0.88, "edgecolor": "none", "pad": 1.2}

    bars_rmse = axes[0].barh(y_pos, comp_df["RMSE_INR"], color=comp_df["Color"], alpha=0.88)
    axes[0].axvline(naive_rmse, color="#b2182b", linestyle="--", linewidth=1.6, label=f"Naive Persistence ({naive_rmse:.2f})")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(comp_df["Model"], fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Held-Out RMSE (INR) — Lower is Better")
    axes[0].set_title("1-Month Forecast RMSE vs. Naive Persistence", pad=22)
    axes[0].set_xlim(0, max(comp_df["RMSE_INR"]) * 1.24)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=8.5, frameon=True)
    for bar, val in zip(bars_rmse, comp_df["RMSE_INR"]):
        axes[0].text(val + 0.7, bar.get_y() + bar.get_height() / 2, f"INR {val:.2f}", va="center", fontsize=8.5, fontweight="bold", bbox=txt_bbox)

    bars_mape = axes[1].barh(y_pos, comp_df["MAPE_Pct"], color=comp_df["Color"], alpha=0.88)
    axes[1].axvline(naive_mape, color="#b2182b", linestyle="--", linewidth=1.6, label=f"Naive Persistence ({naive_mape:.2f}%)")
    axes[1].set_xlabel("Held-Out MAPE (%) — Lower is Better")
    axes[1].set_title("Held-Out Percentage Error (MAPE %) Comparison", pad=22)
    axes[1].set_xlim(0, max(comp_df["MAPE_Pct"]) * 1.24)
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=8.5, frameon=True)
    for bar, val in zip(bars_mape, comp_df["MAPE_Pct"]):
        axes[1].text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=8.5, fontweight="bold", bbox=txt_bbox)

    fig.suptitle(
        "Track C Baseline Benchmark (Jan 2018 - Nov 2020): No ML Model Consistently Beats Naive Persistence Across Metrics",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig
