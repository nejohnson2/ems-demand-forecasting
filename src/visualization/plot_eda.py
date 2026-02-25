"""
EDA visualization.

Reads analysis results from results/eda/ and generates
publication-quality figures to results/figures/eda/.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

from config.logging_config import setup_logging
from config.settings import RESULTS_DIR
from src.visualization.style import (
    BOROUGH_COLORS,
    BOROUGH_LABELS,
    save_figure,
    set_publication_style,
)

logger = setup_logging("visualization.eda")

EDA_DIR = RESULTS_DIR / "eda"
FIG_DIR = RESULTS_DIR / "figures" / "eda"


def plot_all_eda() -> None:
    """Generate all EDA figures."""
    set_publication_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _plot_annual_trend()
    _plot_monthly_heatmap()
    _plot_day_of_week()
    _plot_hour_of_day_by_borough()
    _plot_call_type_distribution()
    _plot_covid_impact()
    _plot_stl_decomposition()
    _plot_response_time_by_borough()
    _plot_borough_annual_trend()
    _plot_weather_correlation()

    logger.info(f"All EDA figures saved to {FIG_DIR}")


def _plot_annual_trend() -> None:
    """Annual incident count trend with COVID annotation."""
    path = EDA_DIR / "annual_trend.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["year"], df["total"], marker="o", linewidth=2, color="#1f77b4")
    ax.fill_between(df["year"], df["total"], alpha=0.1, color="#1f77b4")

    # Annotate COVID dip
    if 2020 in df["year"].values:
        covid_idx = df[df["year"] == 2020].index[0]
        ax.annotate(
            "COVID-19",
            xy=(2020, df.loc[covid_idx, "total"]),
            xytext=(2017, df["total"].max() * 0.85),
            arrowprops=dict(arrowstyle="->", color="red"),
            fontsize=11,
            color="red",
        )

    ax.set_xlabel("Year")
    ax.set_ylabel("Total Annual Incidents")
    ax.set_title("NYC EMS Incident Volume by Year")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x:,.0f}"))

    save_figure(fig, FIG_DIR / "annual_trend")
    logger.info("  → annual_trend")


def _plot_monthly_heatmap() -> None:
    """Month × year heatmap of incident counts."""
    path = EDA_DIR / "month_year_heatmap.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    pivot = df.pivot(index="month", columns="year", values="count")

    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(
        pivot,
        cmap="YlOrRd",
        fmt=",",
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Incident Count"},
    )
    ax.set_ylabel("Month")
    ax.set_xlabel("Year")
    ax.set_title("Monthly EMS Incident Counts (Heatmap)")
    month_labels = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    ax.set_yticklabels(month_labels, rotation=0)

    save_figure(fig, FIG_DIR / "monthly_heatmap")
    logger.info("  → monthly_heatmap")


def _plot_day_of_week() -> None:
    """Day of week pattern."""
    path = EDA_DIR / "day_of_week_pattern.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)

    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(df["dow"], df["count"], color="#2ca02c", edgecolor="white")
    ax.set_xticks(df["dow"])
    ax.set_xticklabels(dow_labels)
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Total Incidents")
    ax.set_title("EMS Incidents by Day of Week")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x:,.0f}"))

    save_figure(fig, FIG_DIR / "day_of_week")
    logger.info("  → day_of_week")


def _plot_hour_of_day_by_borough() -> None:
    """Hour of day pattern by borough."""
    path = EDA_DIR / "hour_of_day_by_borough.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)

    fig, ax = plt.subplots(figsize=(12, 6))
    for borough in BOROUGH_COLORS:
        bdf = df[df["borough"] == borough]
        if not bdf.empty:
            ax.plot(
                bdf["hour"],
                bdf["count"],
                label=BOROUGH_LABELS.get(borough, borough),
                color=BOROUGH_COLORS[borough],
                linewidth=2,
            )

    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Total Incidents")
    ax.set_title("EMS Incidents by Hour of Day and Borough")
    ax.legend()
    ax.set_xticks(range(0, 24, 2))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x:,.0f}"))

    save_figure(fig, FIG_DIR / "hour_of_day_borough")
    logger.info("  → hour_of_day_borough")


def _plot_call_type_distribution() -> None:
    """Top 20 call types horizontal bar chart."""
    path = EDA_DIR / "call_type_distribution.csv"
    if not path.exists():
        return
    df = pd.read_csv(path).head(20)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(df["initial_call_type"][::-1], df["count"][::-1], color="#ff7f0e")
    ax.set_xlabel("Total Incidents")
    ax.set_title("Top 20 EMS Call Types")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x:,.0f}"))

    save_figure(fig, FIG_DIR / "call_type_distribution")
    logger.info("  → call_type_distribution")


def _plot_covid_impact() -> None:
    """COVID impact: rolling average comparison."""
    path = EDA_DIR / "covid_rolling_avg.csv"
    if not path.exists():
        return
    df = pd.read_csv(path, parse_dates=["date"])

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df["date"], df["rolling_7d_avg"], linewidth=1, color="#1f77b4")
    ax.axvspan(
        pd.Timestamp("2020-03-15"),
        pd.Timestamp("2020-06-15"),
        alpha=0.2,
        color="red",
        label="COVID Lockdown",
    )
    ax.axvspan(
        pd.Timestamp("2020-03-01"),
        pd.Timestamp("2022-06-30"),
        alpha=0.05,
        color="orange",
        label="COVID Period",
    )

    ax.set_xlabel("Date")
    ax.set_ylabel("7-Day Rolling Avg Daily Incidents")
    ax.set_title("COVID-19 Impact on NYC EMS Demand")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)

    save_figure(fig, FIG_DIR / "covid_impact")
    logger.info("  → covid_impact")


def _plot_stl_decomposition() -> None:
    """STL decomposition panels."""
    path = EDA_DIR / "stl_decomposition.csv"
    if not path.exists():
        return
    df = pd.read_csv(path, parse_dates=["date"])

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

    panels = [
        ("observed", "Observed", "#1f77b4"),
        ("trend", "Trend", "#ff7f0e"),
        ("seasonal", "Seasonal", "#2ca02c"),
        ("resid", "Residual", "#d62728"),
    ]

    for ax, (col, title, color) in zip(axes, panels):
        ax.plot(df["date"], df[col], linewidth=0.5, color=color)
        ax.set_ylabel(title)
        ax.set_title(title)

    axes[-1].set_xlabel("Date")
    fig.suptitle("STL Decomposition of Daily EMS Incidents", fontsize=14, y=1.01)
    fig.tight_layout()

    save_figure(fig, FIG_DIR / "stl_decomposition")
    logger.info("  → stl_decomposition")


def _plot_response_time_by_borough() -> None:
    """Response time violin/bar chart by borough."""
    path = EDA_DIR / "response_time_by_borough.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [
        BOROUGH_COLORS.get(b, "#333333") for b in df["borough"]
    ]
    bars = ax.bar(
        [BOROUGH_LABELS.get(b, b) for b in df["borough"]],
        df["median"],
        color=colors,
        edgecolor="white",
    )

    # Add p90 as error bar cap
    for bar, p90 in zip(bars, df["p90"]):
        ax.plot(
            [bar.get_x() + bar.get_width() / 2] * 2,
            [bar.get_height(), p90],
            color="black",
            linewidth=1.5,
        )
        ax.plot(
            [bar.get_x() + bar.get_width() / 4, bar.get_x() + 3 * bar.get_width() / 4],
            [p90, p90],
            color="black",
            linewidth=1.5,
        )

    ax.set_ylabel("Response Time (seconds)")
    ax.set_title("Median Incident Response Time by Borough (with P90)")

    save_figure(fig, FIG_DIR / "response_time_borough")
    logger.info("  → response_time_borough")


def _plot_borough_annual_trend() -> None:
    """Borough incident trends over years."""
    path = EDA_DIR / "borough_annual_trend.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)

    fig, ax = plt.subplots(figsize=(12, 6))
    for borough in BOROUGH_COLORS:
        bdf = df[df["borough"] == borough]
        if not bdf.empty:
            ax.plot(
                bdf["year"],
                bdf["count"],
                label=BOROUGH_LABELS.get(borough, borough),
                color=BOROUGH_COLORS[borough],
                marker="o",
                markersize=4,
                linewidth=2,
            )

    ax.set_xlabel("Year")
    ax.set_ylabel("Annual Incidents")
    ax.set_title("EMS Incidents by Borough Over Time")
    ax.legend()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"{x:,.0f}"))

    save_figure(fig, FIG_DIR / "borough_annual_trend")
    logger.info("  → borough_annual_trend")


def _plot_weather_correlation() -> None:
    """Weather correlation bar chart."""
    path = EDA_DIR / "weather_correlations.json"
    if not path.exists():
        return

    with open(path) as f:
        correlations = json.load(f)

    if not correlations:
        return

    sorted_items = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
    names, values = zip(*sorted_items)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#d62728" if v < 0 else "#2ca02c" for v in values]
    ax.barh(list(names)[::-1], list(values)[::-1], color=colors[::-1])
    ax.set_xlabel("Pearson Correlation with Daily Incident Count")
    ax.set_title("Weather Variable Correlations with EMS Demand")
    ax.axvline(x=0, color="black", linewidth=0.5)

    save_figure(fig, FIG_DIR / "weather_correlation")
    logger.info("  → weather_correlation")


if __name__ == "__main__":
    plot_all_eda()
