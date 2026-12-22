"""
SARIMAX forecasting for EMS incidents.

Uses pmdarima auto_arima for order selection, with optional exogenous features.
Daily citywide only (SARIMAX is computationally infeasible at hourly granularity).
Multi-city aware via city_paths().
"""
import argparse
import json

import numpy as np
import pandas as pd
import polars as pl
from statsmodels.tsa.statespace.sarimax import SARIMAX

from config.logging_config import setup_logging
from config.settings import CITY, RANDOM_SEED, city_paths
from src.models.splits import split_daily

logger = setup_logging("models.sarimax")

# Exogenous features to include (lean set — SARIMAX doesn't scale with many)
EXOG_FEATURES = [
    "is_weekend",
    "is_federal_holiday",
    "sin_annual",
    "cos_annual",
    "sin_weekly",
    "cos_weekly",
    "tavg",
    "prcp",
    "snow",
    "ili_pct_lag7",
]


def train_daily_sarimax(city: str | None = None) -> None:
    """Train SARIMAX on daily citywide incident counts."""
    city = city or CITY
    paths = city_paths(city)
    model_dir = paths["results_dir"] / "models" / "sarimax"
    model_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Training daily SARIMAX model for {city}...")

    # Load features
    df = pl.read_parquet(paths["processed_dir"] / "features_daily_citywide.parquet")
    pdf = df.to_pandas()

    # Split
    splits = split_daily(pdf, city=city)
    train_df = splits["train"].copy()
    val_df = splits["val"].copy()
    test_df = splits["test"].copy()

    target_col = "incident_count"

    # Pure SARIMA (no exogenous) — the standard time series baseline
    # Exogenous features are handled by the regression/ML models
    logger.info("Using pure SARIMA (no exogenous features)")

    # Drop rows with NaN target
    for split_df in [train_df, val_df, test_df]:
        mask = split_df[target_col].notna()
        split_df.drop(split_df[~mask].index, inplace=True)

    y_train = train_df[target_col].values
    y_val = val_df[target_col].values
    y_test = test_df[target_col].values

    logger.info(
        f"Training: {len(y_train):,} | Val: {len(y_val):,} | Test: {len(y_test):,}"
    )

    # Auto-select ARIMA order via pmdarima (no exogenous for order selection — faster and more stable)
    logger.info("Running auto_arima for order selection (this may take a while)...")
    try:
        import pmdarima as pm

        auto_model = pm.auto_arima(
            y_train,
            # Omit X for order selection — exogenous added during final fit
            seasonal=True,
            m=7,  # weekly seasonality
            max_p=3,
            max_q=3,
            max_P=1,
            max_Q=1,
            max_d=1,
            max_D=1,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            trace=True,
            random_state=RANDOM_SEED,
        )
        order = auto_model.order
        seasonal_order = auto_model.seasonal_order
        logger.info(f"auto_arima selected: order={order}, seasonal_order={seasonal_order}")
    except Exception as e:
        logger.warning(f"auto_arima failed: {e}. Falling back to (1,1,1)(1,1,1,7)")
        order = (1, 1, 1)
        seasonal_order = (1, 1, 1, 7)

    # Save selected order
    order_info = {
        "order": list(order),
        "seasonal_order": list(seasonal_order),
    }
    with open(model_dir / "daily_order.json", "w") as f:
        json.dump(order_info, f, indent=2)

    # Fit SARIMA on train + val combined for final model
    y_train_val = np.concatenate([y_train, y_val])

    logger.info(f"Fitting SARIMA{order}x{seasonal_order} on train+val ({len(y_train_val):,} obs)...")
    model = SARIMAX(
        y_train_val,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    results = model.fit(disp=False, maxiter=500)

    # Save model summary
    with open(model_dir / "daily_model_summary.txt", "w") as f:
        f.write(results.summary().as_text())
    logger.info(f"AIC: {results.aic:.2f}, BIC: {results.bic:.2f}")

    # One-step-ahead predictions on test set
    # Use apply/extend to feed actual observations and get rolling forecasts
    logger.info(f"Computing one-step-ahead predictions on {len(y_test)} test observations...")

    # Build full series (train+val+test) and fit once, then extract one-step predictions
    y_full = np.concatenate([y_train_val, y_test])

    full_model = SARIMAX(
        y_full,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    # Apply previously estimated params to full series (no re-estimation)
    full_results = full_model.filter(results.params)

    # One-step-ahead predictions for the test period
    pred_obj = full_results.get_prediction(
        start=len(y_train_val),
        end=len(y_full) - 1,
    )
    forecast = pred_obj.predicted_mean

    # Save test predictions
    pd.DataFrame({
        "date": test_df["date"].values,
        "y_true": y_test,
        "y_pred": forecast,
    }).to_csv(model_dir / "daily_test_predictions.csv", index=False)

    # Also save val predictions for uncertainty quantification later
    val_forecast = results.get_prediction(
        start=len(y_train),
        end=len(y_train_val) - 1,
    )
    val_pred = val_forecast.predicted_mean

    pd.DataFrame({
        "date": val_df["date"].values,
        "y_true": y_val,
        "y_pred": val_pred,
    }).to_csv(model_dir / "daily_val_predictions.csv", index=False)

    # Compute test metrics for quick logging
    mae = float(np.mean(np.abs(y_test - forecast)))
    rmse = float(np.sqrt(np.mean((y_test - forecast) ** 2)))
    logger.info(f"Test MAE: {mae:.2f}, RMSE: {rmse:.2f}")
    logger.info(f"SARIMAX model saved to {model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SARIMAX EMS Forecasting")
    parser.add_argument(
        "--granularity",
        choices=["daily"],
        default="daily",
        help="Forecasting granularity (daily only for SARIMAX)",
    )
    parser.add_argument(
        "--city",
        default=None,
        help="City key (nyc/sf/la). Defaults to CITY env var.",
    )
    args = parser.parse_args()

    train_daily_sarimax(city=args.city)
