"""
Model evaluation framework.

Computes MAE, RMSE, MAPE, MASE, R² for all models.
Includes naive baselines for comparison.
"""
import argparse
import json

import numpy as np
import pandas as pd

from config.logging_config import setup_logging
from config.settings import CITY, city_paths, get_city_config

logger = setup_logging("models.evaluate")


def evaluate_all(city: str | None = None) -> None:
    """Evaluate all trained models and create comparison table."""
    city = city or CITY
    paths = city_paths(city)
    cfg = get_city_config(city)

    model_dir = paths["results_dir"] / "models"
    eval_dir = paths["results_dir"] / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    results = []

    # ── Daily Citywide ────────────────────────────────────────────
    logger.info("Evaluating daily citywide models...")

    # XGBoost daily
    xgb_daily = _load_predictions(model_dir / "xgboost" / "daily_test_predictions.csv")
    if xgb_daily is not None:
        metrics = _compute_metrics(
            xgb_daily["y_true"].values,
            xgb_daily["y_pred"].values,
            seasonal_period=7,
        )
        results.append({"model": "XGBoost", "granularity": "Daily-Citywide", **metrics})
        _save_model_metrics("xgboost_daily", metrics, eval_dir)

    # OLS Regression daily
    reg_daily = _load_predictions(model_dir / "regression" / "daily_test_predictions.csv")
    if reg_daily is not None:
        metrics = _compute_metrics(
            reg_daily["y_true"].values,
            reg_daily["y_pred"].values,
            seasonal_period=7,
        )
        results.append({"model": "OLS Regression", "granularity": "Daily-Citywide", **metrics})
        _save_model_metrics("ols_daily", metrics, eval_dir)

    # Lasso daily
    lasso_daily = _load_predictions(model_dir / "regression" / "daily_test_predictions_lasso.csv")
    if lasso_daily is not None:
        metrics = _compute_metrics(
            lasso_daily["y_true"].values,
            lasso_daily["y_pred"].values,
            seasonal_period=7,
        )
        results.append({"model": "Lasso", "granularity": "Daily-Citywide", **metrics})
        _save_model_metrics("lasso_daily", metrics, eval_dir)

    # Naive baselines for daily
    daily_y_true = None
    for src in [xgb_daily, reg_daily, lasso_daily]:
        if src is not None:
            daily_y_true = src["y_true"].values
            break
    if daily_y_true is not None:
        _add_naive_baselines(results, daily_y_true, "Daily-Citywide", seasonal_period=7)

    # ── Hourly by Borough ─────────────────────────────────────────
    regions = cfg.get("regions") or []

    if regions:
        logger.info("Evaluating hourly by-borough models...")

        # XGBoost hourly (global model, evaluate per borough)
        xgb_hourly = _load_predictions(model_dir / "xgboost" / "hourly_test_predictions.csv")
        if xgb_hourly is not None:
            # Overall
            metrics = _compute_metrics(
                xgb_hourly["y_true"].values,
                xgb_hourly["y_pred"].values,
                seasonal_period=168,
            )
            results.append({
                "model": "XGBoost (global)",
                "granularity": "Hourly-Borough",
                **metrics,
            })
            _save_model_metrics("xgboost_hourly_global", metrics, eval_dir)

            # Per borough
            for borough in regions:
                borough_key = borough.lower().replace(" / ", "_").replace(" ", "_")
                mask = xgb_hourly["borough"] == borough
                if mask.sum() > 0:
                    borough_preds = xgb_hourly[mask]
                    metrics = _compute_metrics(
                        borough_preds["y_true"].values,
                        borough_preds["y_pred"].values,
                        seasonal_period=168,
                    )
                    results.append({
                        "model": f"XGBoost ({borough_key})",
                        "granularity": "Hourly-Borough",
                        **metrics,
                    })

        # OLS Regression hourly
        reg_hourly = _load_predictions(model_dir / "regression" / "hourly_test_predictions.csv")
        if reg_hourly is not None:
            metrics = _compute_metrics(
                reg_hourly["y_true"].values,
                reg_hourly["y_pred"].values,
                seasonal_period=168,
            )
            results.append({"model": "OLS Regression (global)", "granularity": "Hourly-Borough", **metrics})

    # ── Comparison Table ──────────────────────────────────────────
    if results:
        comparison = pd.DataFrame(results)
        comparison.to_csv(eval_dir / "model_comparison.csv", index=False)
        logger.info(f"\nModel Comparison:")
        logger.info(f"\n{comparison.to_string(index=False)}")
    else:
        logger.warning("No model predictions found to evaluate.")

    logger.info(f"Evaluation results saved to {eval_dir}")


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    seasonal_period: int = 7,
) -> dict:
    """Compute standard forecasting metrics."""
    # Filter out NaN
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    # MAPE (avoid division by near-zero values)
    nonzero = np.abs(y_true) > 0.5
    mape = float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)

    # R²
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    # MASE (relative to seasonal naive forecast)
    if len(y_true) > seasonal_period:
        naive_errors = np.abs(y_true[seasonal_period:] - y_true[:-seasonal_period])
        naive_mae = np.mean(naive_errors)
        mase = float(mae / naive_mae) if naive_mae > 0 else float("inf")
    else:
        mase = float("nan")

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE": round(mape, 2),
        "MASE": round(mase, 4),
        "R2": round(r2, 4),
    }


def _add_naive_baselines(
    results: list,
    y_true: np.ndarray,
    granularity: str,
    seasonal_period: int,
) -> None:
    """Add naive baseline metrics for comparison."""
    # Seasonal naive: same value as same day/hour last period
    if len(y_true) > seasonal_period:
        naive_pred = np.full_like(y_true, np.nan)
        naive_pred[seasonal_period:] = y_true[:-seasonal_period]
        valid = ~np.isnan(naive_pred)

        metrics = _compute_metrics(
            y_true[valid], naive_pred[valid], seasonal_period
        )
        results.append({
            "model": "Naive Seasonal",
            "granularity": granularity,
            **metrics,
        })

    # Historical mean
    mean_pred = np.full_like(y_true, np.mean(y_true))
    metrics = _compute_metrics(y_true, mean_pred, seasonal_period)
    results.append({
        "model": "Historical Mean",
        "granularity": granularity,
        **metrics,
    })


def _load_predictions(path) -> pd.DataFrame | None:
    """Load prediction CSV if it exists."""
    if path.exists():
        return pd.read_csv(path)
    logger.warning(f"Predictions not found: {path}")
    return None


def _save_model_metrics(name: str, metrics: dict, eval_dir) -> None:
    """Save individual model metrics to JSON."""
    with open(eval_dir / f"{name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate all trained models")
    parser.add_argument(
        "--city",
        default=None,
        help="City key (nyc/sf/seattle). Defaults to CITY env var.",
    )
    args = parser.parse_args()
    evaluate_all(city=args.city)
