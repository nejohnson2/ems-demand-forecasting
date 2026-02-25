"""
Model visualization.

Generates forecast overlays, Prophet components, feature importance,
and SHAP plots.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config.logging_config import setup_logging
from config.settings import RESULTS_DIR
from src.visualization.style import (
    MODEL_COLORS,
    save_figure,
    set_publication_style,
)

logger = setup_logging("visualization.models")

MODEL_DIR = RESULTS_DIR / "models"
FIG_DIR = RESULTS_DIR / "figures" / "models"


def plot_all_models() -> None:
    """Generate all model figures."""
    set_publication_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    _plot_daily_forecast_overlay()
    _plot_prophet_components()
    _plot_xgboost_feature_importance("daily")
    _plot_xgboost_feature_importance("hourly")
    _plot_shap_summary("daily")
    _plot_residuals()
    _plot_regression_coefficients()
    _plot_vif()
    _plot_lstm_training_curves()

    logger.info(f"All model figures saved to {FIG_DIR}")


def _plot_daily_forecast_overlay() -> None:
    """Plot Prophet and XGBoost forecasts vs actual for daily data."""
    fig, ax = plt.subplots(figsize=(14, 6))

    has_data = False

    # Prophet
    prophet_path = MODEL_DIR / "prophet" / "daily_test_predictions.csv"
    if prophet_path.exists():
        prophet = pd.read_csv(prophet_path, parse_dates=["ds"])
        ax.plot(
            prophet["ds"],
            prophet["y_true"],
            label="Actual",
            color="black",
            linewidth=1,
            alpha=0.8,
        )
        ax.plot(
            prophet["ds"],
            prophet["y_pred"],
            label="Prophet",
            color=MODEL_COLORS["Prophet"],
            linewidth=1,
            alpha=0.7,
        )
        ax.fill_between(
            prophet["ds"],
            prophet["y_lower"],
            prophet["y_upper"],
            alpha=0.1,
            color=MODEL_COLORS["Prophet"],
        )
        has_data = True

    # XGBoost
    xgb_path = MODEL_DIR / "xgboost" / "daily_test_predictions.csv"
    if xgb_path.exists():
        xgb = pd.read_csv(xgb_path, parse_dates=["date"])
        if not has_data:
            ax.plot(
                xgb["date"],
                xgb["y_true"],
                label="Actual",
                color="black",
                linewidth=1,
                alpha=0.8,
            )
        ax.plot(
            xgb["date"],
            xgb["y_pred"],
            label="XGBoost",
            color=MODEL_COLORS["XGBoost"],
            linewidth=1,
            alpha=0.7,
        )
        has_data = True

    # LSTM
    lstm_path = MODEL_DIR / "lstm" / "daily_test_predictions.csv"
    if lstm_path.exists():
        lstm = pd.read_csv(lstm_path, parse_dates=["date"])
        if not has_data:
            ax.plot(lstm["date"], lstm["y_true"], label="Actual",
                    color="black", linewidth=1, alpha=0.8)
        ax.plot(lstm["date"], lstm["y_pred"], label="LSTM",
                color=MODEL_COLORS["LSTM"], linewidth=1, alpha=0.7)
        has_data = True

    # TFT
    tft_path = MODEL_DIR / "tft" / "daily_test_predictions.csv"
    if tft_path.exists():
        tft = pd.read_csv(tft_path, parse_dates=["date"])
        if not has_data:
            ax.plot(tft["date"], tft["y_true"], label="Actual",
                    color="black", linewidth=1, alpha=0.8)
        ax.plot(tft["date"], tft["y_pred"], label="TFT",
                color=MODEL_COLORS["TFT"], linewidth=1, alpha=0.7)
        has_data = True

    if has_data:
        ax.set_xlabel("Date")
        ax.set_ylabel("Daily Incident Count")
        ax.set_title("Test Set: Forecast vs Actual (Daily Citywide)")
        ax.legend()
        save_figure(fig, FIG_DIR / "daily_forecast_overlay")
        logger.info("  → daily_forecast_overlay")
    else:
        plt.close(fig)


def _plot_prophet_components() -> None:
    """Plot Prophet trend and seasonality components."""
    path = MODEL_DIR / "prophet" / "daily_components.csv"
    if not path.exists():
        return

    df = pd.read_csv(path, parse_dates=["ds"])

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=False)

    # Trend
    axes[0].plot(df["ds"], df["trend"], color="#1f77b4", linewidth=1.5)
    axes[0].set_ylabel("Trend")
    axes[0].set_title("Prophet Components: Daily Citywide")

    # Weekly seasonality
    if "weekly" in df.columns:
        # Get one week of data
        weekly = df.groupby(df["ds"].dt.dayofweek)["weekly"].mean()
        dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        axes[1].bar(range(7), weekly.values, color="#2ca02c")
        axes[1].set_xticks(range(7))
        axes[1].set_xticklabels(dow_labels)
        axes[1].set_ylabel("Weekly Effect")

    # Yearly seasonality
    if "yearly" in df.columns:
        yearly = df.groupby(df["ds"].dt.dayofyear)["yearly"].mean()
        axes[2].plot(yearly.index, yearly.values, color="#ff7f0e", linewidth=1)
        axes[2].set_xlabel("Day of Year")
        axes[2].set_ylabel("Yearly Effect")

    fig.tight_layout()
    save_figure(fig, FIG_DIR / "prophet_components")
    logger.info("  → prophet_components")


def _plot_xgboost_feature_importance(prefix: str) -> None:
    """Plot top 20 XGBoost features by gain."""
    path = MODEL_DIR / "xgboost" / f"{prefix}_feature_importance.json"
    if not path.exists():
        return

    with open(path) as f:
        importance = json.load(f)

    # Top 20
    items = list(importance.items())[:20]
    names, values = zip(*items)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(list(names)[::-1], list(values)[::-1], color="#ff7f0e")
    ax.set_xlabel("Gain")
    ax.set_title(f"XGBoost Feature Importance ({prefix.title()})")

    save_figure(fig, FIG_DIR / f"xgboost_{prefix}_importance")
    logger.info(f"  → xgboost_{prefix}_importance")


def _plot_shap_summary(prefix: str) -> None:
    """Plot SHAP bee-swarm summary."""
    path = MODEL_DIR / "xgboost" / f"{prefix}_shap_values.npz"
    if not path.exists():
        return

    try:
        import shap

        data = np.load(path, allow_pickle=True)
        shap_values = data["shap_values"]
        feature_names = data["feature_names"]
        X_sample = pd.DataFrame(data["X_sample"], columns=feature_names)

        fig, ax = plt.subplots(figsize=(10, 10))
        shap.summary_plot(
            shap_values,
            X_sample,
            show=False,
            max_display=20,
        )
        plt.title(f"SHAP Feature Impact ({prefix.title()})")
        plt.tight_layout()

        save_figure(plt.gcf(), FIG_DIR / f"shap_{prefix}_summary")
        logger.info(f"  → shap_{prefix}_summary")

    except ImportError:
        logger.warning("shap not installed, skipping SHAP plots")
    except Exception as e:
        logger.warning(f"SHAP plot failed: {e}")


def _plot_residuals() -> None:
    """Plot residual analysis for daily models."""
    for model_name, subdir, date_col in [
        ("Prophet", "prophet", "ds"),
        ("XGBoost", "xgboost", "date"),
        ("OLS", "regression", "date"),
        ("LSTM", "lstm", "date"),
        ("TFT", "tft", "date"),
    ]:
        path = MODEL_DIR / subdir / "daily_test_predictions.csv"
        if not path.exists():
            continue

        df = pd.read_csv(path)
        residuals = df["y_true"] - df["y_pred"]

        fig, axes = plt.subplots(1, 3, figsize=(16, 4))

        # Residual histogram
        axes[0].hist(residuals, bins=50, color="#1f77b4", edgecolor="white")
        axes[0].set_xlabel("Residual")
        axes[0].set_ylabel("Frequency")
        axes[0].set_title("Residual Distribution")
        axes[0].axvline(x=0, color="red", linestyle="--")

        # Residual over time
        axes[1].scatter(
            range(len(residuals)),
            residuals,
            s=5,
            alpha=0.5,
            color="#1f77b4",
        )
        axes[1].axhline(y=0, color="red", linestyle="--")
        axes[1].set_xlabel("Observation Index")
        axes[1].set_ylabel("Residual")
        axes[1].set_title("Residuals Over Time")

        # QQ-like: predicted vs actual
        axes[2].scatter(
            df["y_pred"],
            df["y_true"],
            s=5,
            alpha=0.5,
            color="#1f77b4",
        )
        lims = [
            min(df["y_pred"].min(), df["y_true"].min()),
            max(df["y_pred"].max(), df["y_true"].max()),
        ]
        axes[2].plot(lims, lims, "r--", linewidth=1)
        axes[2].set_xlabel("Predicted")
        axes[2].set_ylabel("Actual")
        axes[2].set_title("Predicted vs Actual")

        fig.suptitle(f"{model_name} Residual Analysis (Daily)", fontsize=13)
        fig.tight_layout()

        save_figure(fig, FIG_DIR / f"residuals_{model_name.lower()}_daily")
        logger.info(f"  → residuals_{model_name.lower()}_daily")


def _plot_regression_coefficients() -> None:
    """Plot OLS standardized coefficients with significance coloring."""
    path = MODEL_DIR / "regression" / "daily_coefficients.csv"
    if not path.exists():
        return

    df = pd.read_csv(path)
    # Top 25 by absolute coefficient
    df["abs_coef"] = df["coef"].abs()
    df = df.nlargest(25, "abs_coef")

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = [MODEL_COLORS["OLS Regression"] if sig else "#cccccc"
              for sig in df["significant"]]
    ax.barh(df["feature"].values[::-1], df["coef"].values[::-1], color=colors[::-1])
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_xlabel("Standardized Coefficient")
    ax.set_title("OLS Regression: Standardized Coefficients (Daily)")

    # Error bars for CIs
    for i, (_, row) in enumerate(df.iloc[::-1].iterrows()):
        ax.plot(
            [row["ci_lower"], row["ci_upper"]],
            [i, i],
            color="black",
            linewidth=0.8,
            alpha=0.5,
        )

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=MODEL_COLORS["OLS Regression"], label="p < 0.05"),
        Patch(facecolor="#cccccc", label="Not significant"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")

    save_figure(fig, FIG_DIR / "regression_coefficients")
    logger.info("  → regression_coefficients")


def _plot_vif() -> None:
    """Plot VIF scores for multicollinearity diagnostics."""
    path = MODEL_DIR / "regression" / "daily_vif.csv"
    if not path.exists():
        return

    df = pd.read_csv(path)
    # Cap infinite VIF for display
    df["vif"] = df["vif"].clip(upper=100)
    df = df.nlargest(25, "vif")

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#d62728" if v > 10 else "#ff7f0e" if v > 5 else "#2ca02c"
              for v in df["vif"]]
    ax.barh(df["feature"].values[::-1], df["vif"].values[::-1], color=colors[::-1])
    ax.axvline(x=5, color="orange", linestyle="--", label="VIF = 5")
    ax.axvline(x=10, color="red", linestyle="--", label="VIF = 10")
    ax.set_xlabel("Variance Inflation Factor")
    ax.set_title("Multicollinearity Diagnostics (Daily Features)")
    ax.legend()

    save_figure(fig, FIG_DIR / "vif_diagnostics")
    logger.info("  → vif_diagnostics")


def _plot_lstm_training_curves() -> None:
    """Plot LSTM training and validation loss curves."""
    for prefix in ["daily", "hourly"]:
        path = MODEL_DIR / "lstm" / f"{prefix}_training_curves.json"
        if not path.exists():
            continue

        with open(path) as f:
            curves = json.load(f)

        epochs = [c["epoch"] for c in curves]
        train_loss = [c["train_loss"] for c in curves]
        val_loss = [c["val_loss"] for c in curves]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(epochs, train_loss, label="Train Loss", color=MODEL_COLORS["LSTM"])
        ax.plot(epochs, val_loss, label="Val Loss", color="#d62728")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title(f"LSTM Training Curves ({prefix.title()})")
        ax.legend()

        # Mark best epoch
        best_idx = np.argmin(val_loss)
        ax.axvline(x=epochs[best_idx], color="gray", linestyle=":", alpha=0.7,
                    label=f"Best epoch: {epochs[best_idx]}")
        ax.legend()

        save_figure(fig, FIG_DIR / f"lstm_{prefix}_training_curves")
        logger.info(f"  → lstm_{prefix}_training_curves")


if __name__ == "__main__":
    plot_all_models()
