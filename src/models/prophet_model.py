"""
Prophet forecasting for EMS incidents.

Supports both daily-citywide and hourly-by-borough granularities.
Uses holidays, weather regressors, and COVID changepoint handling.
"""
import argparse
import json

import pandas as pd
import polars as pl
from prophet import Prophet
from prophet.serialize import model_to_json

from config.logging_config import setup_logging
from config.settings import (
    BOROUGHS,
    PROCESSED_DIR,
    PROPHET_CHANGEPOINT_PRIOR_SCALE,
    PROPHET_SEASONALITY_MODE,
    RAW_DIR,
    RANDOM_SEED,
    RESULTS_DIR,
)
from src.models.splits import split_daily, split_hourly

logger = setup_logging("models.prophet")

MODEL_DIR = RESULTS_DIR / "models" / "prophet"


def train_daily_prophet() -> None:
    """Train Prophet on daily citywide incident counts."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Training daily citywide Prophet model...")

    # Load features
    df = pl.read_parquet(PROCESSED_DIR / "features_daily_citywide.parquet")

    # Prepare Prophet DataFrame (requires 'ds' and 'y' columns)
    pdf = df.select(
        pl.col("date").alias("ds"),
        pl.col("incident_count").alias("y"),
        # Weather regressors (if available)
        *[
            pl.col(c)
            for c in ["tavg", "prcp", "snow"]
            if c in df.columns
        ],
    ).to_pandas()

    pdf["ds"] = pd.to_datetime(pdf["ds"])

    # Split
    splits = split_daily(pdf)
    train_df = splits["train"]
    val_df = splits["val"]

    # Build holiday DataFrame
    holidays_df = _load_prophet_holidays()

    # COVID lockdown as a special "holiday"
    covid_df = pd.DataFrame({
        "holiday": "covid_lockdown",
        "ds": pd.to_datetime(["2020-03-15"]),
        "lower_window": 0,
        "upper_window": 90,
    })
    if holidays_df is not None:
        holidays_df = pd.concat([holidays_df, covid_df], ignore_index=True)
    else:
        holidays_df = covid_df

    # Initialize model
    model = Prophet(
        growth="linear",
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=PROPHET_CHANGEPOINT_PRIOR_SCALE,
        changepoint_range=0.95,
        seasonality_mode=PROPHET_SEASONALITY_MODE,
        holidays=holidays_df,
    )

    # Add monthly seasonality
    model.add_seasonality(name="monthly", period=30.5, fourier_order=5)

    # Add weather regressors
    weather_cols = [c for c in ["tavg", "prcp", "snow"] if c in train_df.columns]
    for col in weather_cols:
        model.add_regressor(col)
        logger.info(f"  Added regressor: {col}")

    # Fill weather NaN for Prophet (it can't handle NaN in regressors)
    for col in weather_cols:
        train_df[col] = train_df[col].fillna(train_df[col].median())
        val_df[col] = val_df[col].fillna(val_df[col].median())

    # Fit
    logger.info(f"Fitting on {len(train_df):,} training rows...")
    model.fit(train_df)

    # Predict on validation
    val_forecast = model.predict(val_df)

    # Save predictions
    val_results = pd.DataFrame({
        "ds": val_df["ds"].values,
        "y_true": val_df["y"].values,
        "y_pred": val_forecast["yhat"].values,
        "y_lower": val_forecast["yhat_lower"].values,
        "y_upper": val_forecast["yhat_upper"].values,
    })
    val_results.to_csv(MODEL_DIR / "daily_val_predictions.csv", index=False)

    # Predict on full test set
    test_df = splits["test"]
    for col in weather_cols:
        test_df[col] = test_df[col].fillna(test_df[col].median())

    test_forecast = model.predict(test_df)
    test_results = pd.DataFrame({
        "ds": test_df["ds"].values,
        "y_true": test_df["y"].values,
        "y_pred": test_forecast["yhat"].values,
        "y_lower": test_forecast["yhat_lower"].values,
        "y_upper": test_forecast["yhat_upper"].values,
    })
    test_results.to_csv(MODEL_DIR / "daily_test_predictions.csv", index=False)

    # Save model
    with open(MODEL_DIR / "daily_model.json", "w") as f:
        f.write(model_to_json(model))

    # Save component data for visualization
    future = model.make_future_dataframe(periods=0, include_history=True)
    for col in weather_cols:
        future[col] = pdf[col].iloc[: len(future)].values
        future[col] = future[col].fillna(future[col].median())

    components = model.predict(future)
    components.to_csv(MODEL_DIR / "daily_components.csv", index=False)

    logger.info(f"Daily Prophet model saved to {MODEL_DIR}")


def train_hourly_prophet() -> None:
    """Train Prophet on hourly per-borough incident counts."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Training hourly by-borough Prophet models...")

    df = pl.read_parquet(PROCESSED_DIR / "features_hourly_borough.parquet")
    holidays_df = _load_prophet_holidays()

    for borough in BOROUGHS:
        borough_key = borough.lower().replace(" / ", "_").replace(" ", "_")
        logger.info(f"  Training Prophet for {borough}...")

        borough_df = df.filter(pl.col("borough") == borough)
        pdf = borough_df.select(
            pl.col("hour").alias("ds"),
            pl.col("incident_count").alias("y"),
        ).to_pandas()
        pdf["ds"] = pd.to_datetime(pdf["ds"])

        splits = split_hourly(pdf)
        train_df = splits["train"]

        model = Prophet(
            growth="linear",
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=True,
            changepoint_prior_scale=PROPHET_CHANGEPOINT_PRIOR_SCALE,
            seasonality_mode=PROPHET_SEASONALITY_MODE,
            holidays=holidays_df,
        )

        logger.info(f"    Fitting on {len(train_df):,} training rows...")
        model.fit(train_df)

        # Predict on test
        test_df = splits["test"]
        test_forecast = model.predict(test_df)

        test_results = pd.DataFrame({
            "ds": test_df["ds"].values,
            "y_true": test_df["y"].values,
            "y_pred": test_forecast["yhat"].values,
            "y_lower": test_forecast["yhat_lower"].values,
            "y_upper": test_forecast["yhat_upper"].values,
        })
        test_results.to_csv(
            MODEL_DIR / f"hourly_{borough_key}_test_predictions.csv", index=False
        )

        with open(MODEL_DIR / f"hourly_{borough_key}_model.json", "w") as f:
            f.write(model_to_json(model))

        logger.info(f"    {borough} model saved.")

    logger.info("All hourly borough Prophet models trained.")


def _load_prophet_holidays() -> pd.DataFrame | None:
    """Load holidays in Prophet format."""
    holidays_path = RAW_DIR / "holidays" / "holidays.csv"
    if not holidays_path.exists():
        logger.warning("Holiday data not found")
        return None

    hdf = pl.read_csv(holidays_path, try_parse_dates=True)
    prophet_holidays = hdf.select(
        pl.col("holiday_name").alias("holiday"),
        pl.col("date").alias("ds"),
    ).to_pandas()
    prophet_holidays["ds"] = pd.to_datetime(prophet_holidays["ds"])
    prophet_holidays["lower_window"] = 0
    prophet_holidays["upper_window"] = 0

    return prophet_holidays


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prophet EMS Forecasting")
    parser.add_argument(
        "--granularity",
        choices=["daily", "hourly"],
        required=True,
        help="Forecasting granularity",
    )
    args = parser.parse_args()

    if args.granularity == "daily":
        train_daily_prophet()
    else:
        train_hourly_prophet()
