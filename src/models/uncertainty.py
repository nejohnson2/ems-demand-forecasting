"""
Prediction intervals via split conformal prediction for daily citywide models.

For each model with validation predictions available, computes absolute
residuals on the validation set, then uses conformal quantiles to construct
prediction intervals on the test set at 80%, 90%, and 95% nominal coverage.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config.logging_config import setup_logging
from config.settings import CITY, city_paths

logger = setup_logging("models.uncertainty")

# Models to evaluate: (display_name, directory, val_file, test_file)
MODELS = [
    ("XGBoost", "xgboost", "daily_val_predictions.csv", "daily_test_predictions.csv"),
    ("SARIMAX", "sarimax", "daily_val_predictions.csv", "daily_test_predictions.csv"),
    ("Prophet", "prophet", "daily_val_predictions.csv", "daily_test_predictions.csv"),
    ("OLS", "regression", "daily_val_predictions.csv", "daily_test_predictions.csv"),
    ("Lasso", "regression", "daily_val_predictions_lasso.csv", "daily_test_predictions_lasso.csv"),
    ("LSTM", "lstm", "daily_val_predictions.csv", "daily_test_predictions.csv"),
    ("TFT", "tft", "daily_val_predictions.csv", "daily_test_predictions.csv"),
]

COVERAGE_LEVELS = [0.80, 0.90, 0.95]


def _load_csv(path: Path) -> pd.DataFrame | None:
    """Load a CSV if it exists, otherwise return None."""
    if path.exists():
        return pd.read_csv(path)
    return None


def compute_conformal_intervals(city: str | None = None) -> None:
    """Compute split conformal prediction intervals for all available models."""
    city = city or CITY
    paths = city_paths(city)

    model_dir = paths["results_dir"] / "models"
    eval_dir = paths["results_dir"] / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Computing conformal prediction intervals for {city}...")

    summary_rows: list[dict] = []

    for display_name, subdir, val_file, test_file in MODELS:
        base = model_dir / subdir
        val_path = base / val_file
        test_path = base / test_file

        # --- Load validation predictions ---
        val_df = _load_csv(val_path)
        if val_df is None:
            logger.warning(
                f"{display_name}: validation predictions not found at {val_path} — skipping conformal."
            )
            continue

        # --- Load test predictions ---
        test_df = _load_csv(test_path)
        if test_df is None:
            logger.warning(
                f"{display_name}: test predictions not found at {test_path} — skipping."
            )
            continue

        logger.info(
            f"{display_name}: loaded {len(val_df)} val and {len(test_df)} test predictions."
        )

        # --- Filter NaNs ---
        val_df = val_df.dropna(subset=["y_true", "y_pred"])
        test_df = test_df.dropna(subset=["y_true", "y_pred"])

        y_val_true = val_df["y_true"].values
        y_val_pred = val_df["y_pred"].values
        y_test_true = test_df["y_true"].values
        y_test_pred = test_df["y_pred"].values

        # --- Absolute residuals on validation set ---
        residuals = np.abs(y_val_true - y_val_pred)
        logger.info(
            f"{display_name}: val residuals — mean={residuals.mean():.2f}, "
            f"median={np.median(residuals):.2f}, max={residuals.max():.2f}"
        )

        # --- Build interval columns for each coverage level ---
        # Find date column (may be 'date', 'ds', or absent)
        date_col = "date" if "date" in test_df.columns else ("ds" if "ds" in test_df.columns else None)
        if date_col:
            interval_df = test_df[[date_col, "y_true", "y_pred"]].copy()
            interval_df = interval_df.rename(columns={date_col: "date"})
        else:
            interval_df = test_df[["y_true", "y_pred"]].copy()
            interval_df.insert(0, "date", range(len(interval_df)))

        for level in COVERAGE_LEVELS:
            q = float(np.quantile(residuals, level))
            lower = y_test_pred - q
            upper = y_test_pred + q

            pct = int(level * 100)
            interval_df[f"lower_{pct}"] = lower
            interval_df[f"upper_{pct}"] = upper

            # Empirical coverage
            covered = ((y_test_true >= lower) & (y_test_true <= upper)).mean()
            avg_width = 2 * q

            logger.info(
                f"{display_name}: {pct}% — conformal q={q:.2f}, "
                f"empirical coverage={covered:.3f}, avg width={avg_width:.2f}"
            )

            summary_rows.append({
                "city": city,
                "model": display_name,
                "method": "split_conformal",
                "nominal_coverage": level,
                "empirical_coverage": round(float(covered), 4),
                "avg_width": round(avg_width, 2),
            })

        # --- Save per-model interval file ---
        out_path = base / "daily_prediction_intervals.csv"
        interval_df.to_csv(out_path, index=False)
        logger.info(f"{display_name}: saved prediction intervals to {out_path}")

    # --- Save summary ---
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = eval_dir / "uncertainty_daily.csv"
        summary_df.to_csv(summary_path, index=False)
        logger.info(f"Uncertainty summary saved to {summary_path}")
        logger.info(f"\n{summary_df.to_string(index=False)}")
    else:
        logger.warning("No models had both val and test predictions — nothing to compute.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute conformal prediction intervals for daily citywide models"
    )
    parser.add_argument(
        "--city",
        default=None,
        help="City key (nyc/sf/la). Defaults to CITY env var.",
    )
    args = parser.parse_args()
    compute_conformal_intervals(city=args.city)
