"""
Prophet forecasting for EMS incidents.

Supports both daily-citywide and hourly-by-region granularities.
Uses holidays, weather regressors, and COVID changepoint handling.
Multi-city aware: pass ``city`` to each entry point or set the CITY env var.
"""
import argparse
import json

import pandas as pd
import polars as pl
from prophet import Prophet
from prophet.serialize import model_to_json

from config.logging_config import setup_logging
from config.settings import (
    CITY,
    PROPHET_CHANGEPOINT_PRIOR_SCALE,
    PROPHET_SEASONALITY_MODE,
    RANDOM_SEED,
    city_paths,
    get_city_config,
)
from src.models.splits import split_daily, split_hourly

logger = setup_logging("models.prophet")


def train_daily_prophet(city: str | None = None) -> None:
    """Train Prophet on daily citywide incident counts."""
    city = city or CITY
    paths = city_paths(city)
    model_dir = paths["results_dir"] / "models" / "prophet"
    model_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Training daily citywide Prophet model for %s...", city)

    # Load features
    df = pl.read_parquet(paths["processed_dir"] / "features_daily_citywide.parquet")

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
    splits = split_daily(pdf, city=city)
    train_df = splits["train"]
    val_df = splits["val"]

    # Build holiday DataFrame
    holidays_df = _load_prophet_holidays(paths)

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
    # Use training medians for all splits to prevent data leakage
    train_medians = {col: train_df[col].median() for col in weather_cols}
    for col in weather_cols:
        train_df[col] = train_df[col].fillna(train_medians[col])
        val_df[col] = val_df[col].fillna(train_medians[col])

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
    val_results.to_csv(model_dir / "daily_val_predictions.csv", index=False)

    # Predict on full test set
    test_df = splits["test"]
    for col in weather_cols:
        test_df[col] = test_df[col].fillna(train_medians[col])

    test_forecast = model.predict(test_df)
    test_results = pd.DataFrame({
        "ds": test_df["ds"].values,
        "y_true": test_df["y"].values,
        "y_pred": test_forecast["yhat"].values,
        "y_lower": test_forecast["yhat_lower"].values,
        "y_upper": test_forecast["yhat_upper"].values,
    })
    test_results.to_csv(model_dir / "daily_test_predictions.csv", index=False)

    # Save model
    with open(model_dir / "daily_model.json", "w") as f:
        f.write(model_to_json(model))

    # Save component data for visualization
    future = model.make_future_dataframe(periods=0, include_history=True)
    for col in weather_cols:
        future[col] = pdf[col].iloc[: len(future)].values
        future[col] = future[col].fillna(future[col].median())

    components = model.predict(future)
    components.to_csv(model_dir / "daily_components.csv", index=False)

    logger.info(f"Daily Prophet model saved to {model_dir}")


def train_hourly_prophet(city: str | None = None) -> None:
    """Train Prophet on hourly per-region incident counts."""
    city = city or CITY
    paths = city_paths(city)
    cfg = get_city_config(city)
    model_dir = paths["results_dir"] / "models" / "prophet"
    model_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Training hourly by-region Prophet models for %s...", city)

    df = pl.read_parquet(paths["processed_dir"] / "features_hourly_geo.parquet")
    holidays_df = _load_prophet_holidays(paths)

    # Determine regions: use config if available, otherwise discover from data
    regions = cfg["regions"]
    if regions is None:
        regions = df["borough"].unique().sort().to_list()
        logger.info("Discovered %d regions from data: %s", len(regions), regions)

    for region in regions:
        region_key = region.lower().replace(" / ", "_").replace(" ", "_")
        logger.info(f"  Training Prophet for {region}...")

        region_df = df.filter(pl.col("borough") == region)
        pdf = region_df.select(
            pl.col("hour").alias("ds"),
            pl.col("incident_count").alias("y"),
        ).to_pandas()
        pdf["ds"] = pd.to_datetime(pdf["ds"])

        splits = split_hourly(pdf, city=city)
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
            model_dir / f"hourly_{region_key}_test_predictions.csv", index=False
        )

        with open(model_dir / f"hourly_{region_key}_model.json", "w") as f:
            f.write(model_to_json(model))

        logger.info(f"    {region} model saved.")

    logger.info("All hourly region Prophet models trained.")


def _load_prophet_holidays(paths: dict) -> pd.DataFrame | None:
    """Load holidays in Prophet format."""
    holidays_path = paths["holidays_csv"]
    if not holidays_path.exists():
        logger.warning("Holiday data not found at %s", holidays_path)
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
    parser.add_argument(
        "--city",
        type=str,
        default=None,
        help="City key (default: CITY env var)",
    )
    args = parser.parse_args()

    if args.granularity == "daily":
        train_daily_prophet(city=args.city)
    else:
        train_hourly_prophet(city=args.city)
