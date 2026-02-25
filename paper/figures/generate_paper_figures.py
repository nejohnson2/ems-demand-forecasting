"""
Generate publication-quality multi-panel figures for the Nature Cities paper.

Reads results from the project's results/ directory and creates composite
figures sized for Nature column width (180 mm). Also copies existing
pipeline figures that are used directly in the paper.

Usage:
    python paper/figures/generate_paper_figures.py
"""
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

# Add project root so we can reuse the visualization style module
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.visualization.style import (
    BOROUGH_COLORS,
    BOROUGH_LABELS,
    MODEL_COLORS,
    set_publication_style,
)

RESULTS_DIR = PROJECT_ROOT / "results"
PAPER_FIG_DIR = Path(__file__).resolve().parent

# Nature Cities: 180 mm max width = 7.087 inches
NATURE_WIDTH = 7.087


def _save(fig: plt.Figure, name: str) -> None:
    """Save figure as PDF and PNG."""
    for fmt in ("pdf", "png"):
        fig.savefig(
            PAPER_FIG_DIR / f"{name}.{fmt}",
            format=fmt,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.05,
        )
    plt.close(fig)
    print(f"  -> {name}")


def generate_fig1_data_overview() -> None:
    """Figure 1: Three-panel data overview (annual trend, hourly borough, STL)."""
    fig = plt.figure(figsize=(NATURE_WIDTH, 10))
    gs = gridspec.GridSpec(3, 1, height_ratios=[1, 1, 1.5], hspace=0.35)

    # ── Panel (a): Annual incident trend ──────────────────────────
    ax_a = fig.add_subplot(gs[0])
    annual = pd.read_csv(RESULTS_DIR / "eda" / "annual_trend.csv")
    ax_a.plot(annual["year"], annual["total"], marker="o", linewidth=1.5,
              markersize=4, color="#1f77b4")
    ax_a.fill_between(annual["year"], annual["total"], alpha=0.08, color="#1f77b4")

    if 2020 in annual["year"].values:
        covid_idx = annual[annual["year"] == 2020].index[0]
        ax_a.annotate(
            "COVID-19",
            xy=(2020, annual.loc[covid_idx, "total"]),
            xytext=(2012, annual["total"].max() * 0.78),
            arrowprops=dict(arrowstyle="->", color="red", lw=1.2),
            fontsize=8, color="red", fontweight="bold",
        )

    ax_a.set_ylabel("Annual incidents")
    ax_a.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1e6:.1f}M"))
    ax_a.set_xlabel("Year")
    ax_a.text(-0.08, 1.05, "a", transform=ax_a.transAxes,
              fontsize=12, fontweight="bold", va="bottom")

    # ── Panel (b): Hourly pattern by borough ──────────────────────
    ax_b = fig.add_subplot(gs[1])
    hourly = pd.read_csv(RESULTS_DIR / "eda" / "hour_of_day_by_borough.csv")
    for borough in BOROUGH_COLORS:
        bdf = hourly[hourly["borough"] == borough]
        if not bdf.empty:
            ax_b.plot(
                bdf["hour"], bdf["count"],
                label=BOROUGH_LABELS.get(borough, borough),
                color=BOROUGH_COLORS[borough], linewidth=1.5,
            )
    ax_b.set_xlabel("Hour of day")
    ax_b.set_ylabel("Total incidents")
    ax_b.set_xticks(range(0, 24, 3))
    ax_b.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1e6:.1f}M"))
    ax_b.legend(fontsize=7, ncol=3, loc="upper left", framealpha=0.8)
    ax_b.text(-0.08, 1.05, "b", transform=ax_b.transAxes,
              fontsize=12, fontweight="bold", va="bottom")

    # ── Panel (c): STL decomposition ──────────────────────────────
    stl = pd.read_csv(RESULTS_DIR / "eda" / "stl_decomposition.csv", parse_dates=["date"])
    gs_c = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=gs[2], hspace=0.15)

    components = [
        ("observed", "Observed", "#1f77b4"),
        ("trend", "Trend", "#ff7f0e"),
        ("seasonal", "Seasonal", "#2ca02c"),
        ("resid", "Residual", "#d62728"),
    ]

    for i, (col, label, color) in enumerate(components):
        ax = fig.add_subplot(gs_c[i])
        ax.plot(stl["date"], stl[col], linewidth=0.3, color=color)
        ax.set_ylabel(label, fontsize=7)
        ax.tick_params(axis="both", labelsize=7)
        if i < 3:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Date")
        if i == 0:
            ax.text(-0.08, 1.15, "c", transform=ax.transAxes,
                    fontsize=12, fontweight="bold", va="bottom")

    _save(fig, "fig1_data_overview")


def generate_fig4_interpretability() -> None:
    """Figure 4: Two-panel interpretability (OLS coefficients + SHAP)."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(NATURE_WIDTH, 4.5))

    # ── Panel (a): OLS standardized coefficients ──────────────────
    coef_df = pd.read_csv(RESULTS_DIR / "models" / "regression" / "daily_coefficients.csv")
    coef_df["abs_coef"] = coef_df["coef"].abs()
    coef_df = coef_df.nlargest(15, "abs_coef")

    colors = [MODEL_COLORS["OLS Regression"] if sig else "#cccccc"
              for sig in coef_df["significant"]]
    y_pos = range(len(coef_df))
    ax_a.barh(
        list(y_pos),
        coef_df["coef"].values[::-1],
        color=colors[::-1],
        height=0.7,
    )
    ax_a.set_yticks(list(y_pos))
    ax_a.set_yticklabels(coef_df["feature"].values[::-1], fontsize=7)
    ax_a.axvline(x=0, color="black", linewidth=0.5)
    ax_a.set_xlabel("Standardized coefficient", fontsize=8)

    # CI error bars
    for i, (_, row) in enumerate(coef_df.iloc[::-1].iterrows()):
        ax_a.plot(
            [row["ci_lower"], row["ci_upper"]], [i, i],
            color="black", linewidth=0.6, alpha=0.5,
        )

    from matplotlib.patches import Patch
    ax_a.legend(
        handles=[
            Patch(facecolor=MODEL_COLORS["OLS Regression"], label="p < 0.05"),
            Patch(facecolor="#cccccc", label="Not significant"),
        ],
        fontsize=6, loc="lower right",
    )
    ax_a.text(-0.15, 1.05, "a", transform=ax_a.transAxes,
              fontsize=12, fontweight="bold", va="bottom")

    # ── Panel (b): SHAP beeswarm ─────────────────────────────────
    shap_path = RESULTS_DIR / "models" / "xgboost" / "daily_shap_values.npz"
    try:
        import shap

        data = np.load(shap_path, allow_pickle=True)
        shap_values = data["shap_values"]
        feature_names = list(data["feature_names"])
        X_sample = pd.DataFrame(data["X_sample"], columns=feature_names)

        plt.sca(ax_b)
        shap.summary_plot(
            shap_values, X_sample,
            show=False, max_display=15, plot_size=None,
        )
        ax_b.set_xlabel("SHAP value", fontsize=8)
        ax_b.tick_params(axis="y", labelsize=7)
        ax_b.text(-0.15, 1.05, "b", transform=ax_b.transAxes,
                  fontsize=12, fontweight="bold", va="bottom")

    except (ImportError, Exception) as e:
        # Fallback: bar chart from shap_importance.json
        print(f"  SHAP beeswarm failed ({e}), using importance bar chart")
        import json
        imp_path = RESULTS_DIR / "models" / "xgboost" / "daily_shap_importance.json"
        if imp_path.exists():
            with open(imp_path) as f:
                imp = json.load(f)
            items = list(imp.items())[:15]
            names, vals = zip(*items)
            ax_b.barh(list(range(len(names))), list(vals)[::-1], color="#ff7f0e")
            ax_b.set_yticks(list(range(len(names))))
            ax_b.set_yticklabels(list(names)[::-1], fontsize=7)
            ax_b.set_xlabel("Mean |SHAP value|", fontsize=8)

        ax_b.text(-0.15, 1.05, "b", transform=ax_b.transAxes,
                  fontsize=12, fontweight="bold", va="bottom")

    fig.tight_layout()
    _save(fig, "fig4_interpretability")


def copy_existing_figures() -> None:
    """Copy existing pipeline figures that are used directly in the paper."""
    copies = [
        ("evaluation/comparison_daily_citywide.pdf", "fig2_model_comparison.pdf"),
        ("models/daily_forecast_overlay.pdf", "fig3_forecast_overlay.pdf"),
    ]
    for src_rel, dst_name in copies:
        src = RESULTS_DIR / "figures" / src_rel
        dst = PAPER_FIG_DIR / dst_name
        if src.exists():
            shutil.copy2(src, dst)
            print(f"  -> {dst_name} (copied)")
        else:
            print(f"  WARNING: {src} not found, skipping")


def main() -> None:
    set_publication_style()
    # Override for Nature sizing
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
    })

    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating paper figures...")

    generate_fig1_data_overview()
    generate_fig4_interpretability()
    copy_existing_figures()

    print("Done.")


if __name__ == "__main__":
    main()
