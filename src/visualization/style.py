"""
Publication-quality matplotlib/seaborn theme for EMS Forecasting.

All figures use consistent styling: 300 DPI, serif fonts, borough color palette.
"""
import matplotlib.pyplot as plt
import seaborn as sns

# Borough color palette
BOROUGH_COLORS = {
    "MANHATTAN": "#1f77b4",
    "BRONX": "#ff7f0e",
    "BROOKLYN": "#2ca02c",
    "QUEENS": "#d62728",
    "RICHMOND / STATEN ISLAND": "#9467bd",
}

# Short labels for plots
BOROUGH_LABELS = {
    "MANHATTAN": "Manhattan",
    "BRONX": "Bronx",
    "BROOKLYN": "Brooklyn",
    "QUEENS": "Queens",
    "RICHMOND / STATEN ISLAND": "Staten Island",
}

# Model colors
MODEL_COLORS = {
    "Prophet": "#1f77b4",
    "XGBoost": "#ff7f0e",
    "OLS Regression": "#2ca02c",
    "Lasso": "#d62728",
    "LSTM": "#9467bd",
    "TFT": "#8c564b",
    "Naive Seasonal": "#7f7f7f",
    "Historical Mean": "#bcbd22",
}

FIGURE_DIR_EDA = "results/figures/eda"
FIGURE_DIR_MODELS = "results/figures/models"
FIGURE_DIR_EVAL = "results/figures/evaluation"


def set_publication_style() -> None:
    """Configure matplotlib for publication-quality figures."""
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 11,
        "font.family": "serif",
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "figure.figsize": (10, 6),
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })
    sns.set_context("paper", font_scale=1.2)
    sns.set_palette("colorblind")


def save_figure(fig, path, formats=("png", "pdf")) -> None:
    """Save figure in multiple formats."""
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        fig.savefig(p.with_suffix(f".{fmt}"), format=fmt)

    plt.close(fig)
