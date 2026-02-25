"""
Model evaluation framework.

Computes MAE, RMSE, MAPE, MASE, R² for all models.
Includes naive baselines for comparison.
"""
import json

import numpy as np
import pandas as pd

from config.logging_config import setup_logging
from config.settings import BOROUGHS, RESULTS_DIR

logger = setup_logging("models.evaluate")

MODEL_DIR = RESULTS_DIR / "models"
EVAL_DIR = RESULTS_DIR / "evaluation"


def evaluate_all() -> None:
    """Evaluate all trained models and create comparison table."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    # ── Daily Citywide ────────────────────────────────────────────
    logger.info("Evaluating daily citywide models...")

    # Prophet daily
    prophet_daily = _load_predictions(MODEL_DIR / "prophet" / "daily_test_predictions.csv")
    if prophet_daily is not None:
        metrics = _compute_metrics(
            prophet_daily["y_true"].values,
            prophet_daily["y_pred"].values,
            seasonal_period=7,
        )
        results.append({"model": "Prophet", "granularity": "Daily-Citywide", **metrics})
        _save_model_metrics("prophet_daily", metrics)

    # XGBoost daily
    xgb_daily = _load_predictions(MODEL_DIR / "xgboost" / "daily_test_predictions.csv")
    if xgb_daily is not None:
        metrics = _compute_metrics(
            xgb_daily["y_true"].values,
            xgb_daily["y_pred"].values,
            seasonal_period=7,
        )
        results.append({"model": "XGBoost", "granularity": "Daily-Citywide", **metrics})
        _save_model_metrics("xgboost_daily", metrics)

    # OLS Regression daily
    reg_daily = _load_predictions(MODEL_DIR / "regression" / "daily_test_predictions.csv")
    if reg_daily is not None:
        metrics = _compute_metrics(
            reg_daily["y_true"].values,
            reg_daily["y_pred"].values,
            seasonal_period=7,
        )
        results.append({"model": "OLS Regression", "granularity": "Daily-Citywide", **metrics})
        _save_model_metrics("ols_daily", metrics)

    # Lasso daily
    lasso_daily = _load_predictions(MODEL_DIR / "regression" / "daily_test_predictions_lasso.csv")
    if lasso_daily is not None:
        metrics = _compute_metrics(
            lasso_daily["y_true"].values,
            lasso_daily["y_pred"].values,
            seasonal_period=7,
        )
        results.append({"model": "Lasso", "granularity": "Daily-Citywide", **metrics})
        _save_model_metrics("lasso_daily", metrics)

    # LSTM daily
    lstm_daily = _load_predictions(MODEL_DIR / "lstm" / "daily_test_predictions.csv")
    if lstm_daily is not None:
        metrics = _compute_metrics(
            lstm_daily["y_true"].values,
            lstm_daily["y_pred"].values,
            seasonal_period=7,
        )
        results.append({"model": "LSTM", "granularity": "Daily-Citywide", **metrics})
        _save_model_metrics("lstm_daily", metrics)

    # TFT daily
    tft_daily = _load_predictions(MODEL_DIR / "tft" / "daily_test_predictions.csv")
    if tft_daily is not None:
        metrics = _compute_metrics(
            tft_daily["y_true"].values,
            tft_daily["y_pred"].values,
            seasonal_period=7,
        )
        results.append({"model": "TFT", "granularity": "Daily-Citywide", **metrics})
        _save_model_metrics("tft_daily", metrics)

    # Naive baselines for daily
    daily_y_true = None
    for src in [prophet_daily, xgb_daily, reg_daily, lstm_daily, tft_daily]:
        if src is not None:
            daily_y_true = src["y_true"].values
            break
    if daily_y_true is not None:
        _add_naive_baselines(results, daily_y_true, "Daily-Citywide", seasonal_period=7)

    # ── Hourly by Borough ─────────────────────────────────────────
    logger.info("Evaluating hourly by-borough models...")

    # Prophet hourly (per borough)
    for borough in BOROUGHS:
        borough_key = borough.lower().replace(" / ", "_").replace(" ", "_")
        path = MODEL_DIR / "prophet" / f"hourly_{borough_key}_test_predictions.csv"
        preds = _load_predictions(path)
        if preds is not None:
            metrics = _compute_metrics(
                preds["y_true"].values,
                preds["y_pred"].values,
                seasonal_period=168,
            )
            results.append({
                "model": f"Prophet ({borough_key})",
                "granularity": "Hourly-Borough",
                **metrics,
            })

    # XGBoost hourly (global model, evaluate per borough)
    xgb_hourly = _load_predictions(MODEL_DIR / "xgboost" / "hourly_test_predictions.csv")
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
        _save_model_metrics("xgboost_hourly_global", metrics)

        # Per borough
        for borough in BOROUGHS:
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
    reg_hourly = _load_predictions(MODEL_DIR / "regression" / "hourly_test_predictions.csv")
    if reg_hourly is not None:
        metrics = _compute_metrics(
            reg_hourly["y_true"].values,
            reg_hourly["y_pred"].values,
            seasonal_period=168,
        )
        results.append({"model": "OLS Regression (global)", "granularity": "Hourly-Borough", **metrics})

    # LSTM hourly
    lstm_hourly = _load_predictions(MODEL_DIR / "lstm" / "hourly_test_predictions.csv")
    if lstm_hourly is not None:
        metrics = _compute_metrics(
            lstm_hourly["y_true"].values,
            lstm_hourly["y_pred"].values,
            seasonal_period=168,
        )
        results.append({"model": "LSTM (global)", "granularity": "Hourly-Borough", **metrics})

    # TFT hourly
    tft_hourly = _load_predictions(MODEL_DIR / "tft" / "hourly_test_predictions.csv")
    if tft_hourly is not None:
        metrics = _compute_metrics(
            tft_hourly["y_true"].values,
            tft_hourly["y_pred"].values,
            seasonal_period=168,
        )
        results.append({"model": "TFT (global)", "granularity": "Hourly-Borough", **metrics})

    # ── Comparison Table ──────────────────────────────────────────
    if results:
        comparison = pd.DataFrame(results)
        comparison.to_csv(EVAL_DIR / "model_comparison.csv", index=False)
        logger.info(f"\nModel Comparison:")
        logger.info(f"\n{comparison.to_string(index=False)}")
    else:
        logger.warning("No model predictions found to evaluate.")

    logger.info(f"Evaluation results saved to {EVAL_DIR}")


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


def _save_model_metrics(name: str, metrics: dict) -> None:
    """Save individual model metrics to JSON."""
    with open(EVAL_DIR / f"{name}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    evaluate_all()
