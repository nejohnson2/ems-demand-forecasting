"""
Evaluation visualization.

Generates model comparison charts and error analysis figures.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config.logging_config import setup_logging
from config.settings import RESULTS_DIR
from src.visualization.style import (
    MODEL_COLORS,
    save_figure,
    set_publication_style,
)

logger = setup_logging("visualization.evaluation")

EVAL_DIR = RESULTS_DIR / "evaluation"
FIG_DIR = RESULTS_DIR / "figures" / "evaluation"


def plot_all_evaluation() -> None:
    """Generate all evaluation figures."""
    set_publication_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _plot_model_comparison()
    _plot_metric_bars()

    logger.info(f"All evaluation figures saved to {FIG_DIR}")


def _plot_model_comparison() -> None:
    """Model comparison grouped bar chart."""
    path = EVAL_DIR / "model_comparison.csv"
    if not path.exists():
        logger.warning("No model comparison data found")
        return

    df = pd.read_csv(path)

    # Separate daily and hourly
    for granularity in df["granularity"].unique():
        gdf = df[df["granularity"] == granularity].copy()
        if gdf.empty:
            continue

        metrics = ["MAE", "RMSE", "MAPE"]
        n_models = len(gdf)
        x = np.arange(len(metrics))
        width = 0.8 / n_models

        fig, ax = plt.subplots(figsize=(12, 6))

        for i, (_, row) in enumerate(gdf.iterrows()):
            model_name = row["model"]
            values = [row[m] for m in metrics]
            color = MODEL_COLORS.get(
                model_name.split(" (")[0],
                plt.cm.tab10(i / max(n_models, 1)),
            )
            bars = ax.bar(
                x + i * width - (n_models - 1) * width / 2,
                values,
                width,
                label=model_name,
                color=color,
                edgecolor="white",
            )
            # Add value labels
            for bar, val in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylabel("Metric Value")
        ax.set_title(f"Model Comparison: {granularity}")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        fig.tight_layout()

        slug = granularity.lower().replace("-", "_").replace(" ", "_")
        save_figure(fig, FIG_DIR / f"comparison_{slug}")
        logger.info(f"  → comparison_{slug}")


def _plot_metric_bars() -> None:
    """R² and MASE comparison bars."""
    path = EVAL_DIR / "model_comparison.csv"
    if not path.exists():
        return

    df = pd.read_csv(path)

    # R² comparison for daily models
    daily = df[df["granularity"] == "Daily-Citywide"]
    if not daily.empty and "R2" in daily.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = [
            MODEL_COLORS.get(m.split(" (")[0], "#333333")
            for m in daily["model"]
        ]
        ax.barh(daily["model"], daily["R2"], color=colors)
        ax.set_xlabel("R² Score")
        ax.set_title("Model R² Comparison (Daily Citywide)")
        ax.set_xlim(0, 1)

        for i, (_, row) in enumerate(daily.iterrows()):
            ax.text(
                row["R2"] + 0.01,
                i,
                f"{row['R2']:.4f}",
                va="center",
                fontsize=10,
            )

        save_figure(fig, FIG_DIR / "r2_comparison_daily")
        logger.info("  → r2_comparison_daily")

    # MASE comparison (all models)
    if "MASE" in df.columns:
        valid = df[df["MASE"].notna() & (df["MASE"] < 10)]
        if not valid.empty:
            fig, ax = plt.subplots(figsize=(12, max(5, len(valid) * 0.4)))
            ax.barh(valid["model"], valid["MASE"], color="#ff7f0e")
            ax.axvline(x=1.0, color="red", linestyle="--", label="MASE=1 (Naive baseline)")
            ax.set_xlabel("MASE")
            ax.set_title("Mean Absolute Scaled Error (lower is better)")
            ax.legend()

            save_figure(fig, FIG_DIR / "mase_comparison")
            logger.info("  → mase_comparison")


if __name__ == "__main__":
    plot_all_evaluation()
