"""
Temporal Fusion Transformer for EMS incident forecasting.

Uses pytorch-forecasting's TFT implementation with Lightning for training.
Provides built-in variable importance via the Variable Selection Network.
Supports daily-citywide and hourly-by-geo granularities.
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
import polars as pl
import torch

from config.logging_config import setup_logging
from config.settings import (
    CITY,
    RANDOM_SEED,
    TFT_BATCH_SIZE_DAILY,
    TFT_BATCH_SIZE_HOURLY,
    TFT_MAX_ENCODER_DAILY,
    TFT_MAX_ENCODER_HOURLY,
    TFT_MAX_EPOCHS_DAILY,
    TFT_MAX_EPOCHS_HOURLY,
    TFT_PATIENCE,
    city_paths,
    get_city_config,
)

logger = setup_logging("models.tft")

# Features known in the future (calendar, Fourier, daylight)
KNOWN_REALS_DAILY = [
    "day_of_week", "day_of_month", "month", "quarter", "day_of_year",
    "sin_annual", "cos_annual", "sin_weekly", "cos_weekly",
    "daylight_hours", "years_since_start",
]
KNOWN_CATEGORICALS_DAILY = [
    "is_weekend", "is_holiday", "is_federal_holiday", "is_nyc_event",
    "is_holiday_eve", "is_day_after_holiday", "is_full_moon",
    "is_covid_lockdown", "is_covid_period",
]

# Features only known up to the present
UNKNOWN_REALS_DAILY = [
    "tmax", "tmin", "tavg", "prcp", "snow", "snwd", "awnd", "temp_range",
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_28", "lag_365",
    "rolling_mean_7d", "rolling_std_7d", "rolling_mean_14d", "rolling_std_14d",
    "rolling_mean_30d", "rolling_std_30d", "expanding_mean",
    "ili_pct_lag7", "num_ili_lag7",
]
UNKNOWN_CATEGORICALS_DAILY = ["is_rain", "is_snow"]

KNOWN_REALS_HOURLY = [
    "hour_of_day", "day_of_week", "day_of_month", "month", "quarter",
    "day_of_year", "sin_annual", "cos_annual", "sin_weekly", "cos_weekly",
    "sin_daily", "cos_daily", "daylight_hours",
]
KNOWN_CATEGORICALS_HOURLY = [
    "is_weekend", "is_holiday", "is_federal_holiday", "is_nyc_event",
    "is_holiday_eve", "is_day_after_holiday", "is_full_moon", "is_daylight",
    "is_covid_lockdown", "is_covid_period",
]
UNKNOWN_REALS_HOURLY = [
    "lag_1", "lag_24", "lag_48", "lag_168",
    "rolling_mean_24h", "rolling_std_24h",
    "rolling_mean_168h", "rolling_std_168h",
    "ili_pct_lag7", "num_ili_lag7",
]


def _filter_existing_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Return only columns that exist in the DataFrame."""
    return [c for c in cols if c in df.columns]


def train_daily_tft(city: str | None = None) -> None:
    """Train TFT on daily citywide data."""
    import lightning.pytorch as L
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.metrics import QuantileLoss

    city = city or CITY
    paths = city_paths(city)
    cfg = get_city_config(city)
    model_dir = paths["results_dir"] / "models" / "tft"

    model_dir.mkdir(parents=True, exist_ok=True)
    L.seed_everything(RANDOM_SEED)
    warnings.filterwarnings("ignore", ".*does not have many workers.*")

    logger.info("Training daily TFT model...")

    df = pl.read_parquet(paths["processed_dir"] / "features_daily_citywide.parquet")
    pdf = df.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])

    # Add required columns for TFT
    pdf = pdf.sort_values("date").reset_index(drop=True)
    pdf["time_idx"] = range(len(pdf))
    pdf["group"] = "citywide"  # Single group for daily
    # Target must be float for continuous regression
    pdf["incident_count"] = pdf["incident_count"].astype(float)

    # Cast booleans to string for categorical handling
    bool_cols = pdf.select_dtypes(include="bool").columns
    for c in bool_cols:
        pdf[c] = pdf[c].astype(str)

    # Drop rows with NaN in target
    pdf = pdf.dropna(subset=["incident_count"])

    # Filter to columns that exist
    known_reals = _filter_existing_cols(pdf, KNOWN_REALS_DAILY)
    known_cats = _filter_existing_cols(pdf, KNOWN_CATEGORICALS_DAILY)
    unknown_reals = _filter_existing_cols(pdf, UNKNOWN_REALS_DAILY)
    unknown_cats = _filter_existing_cols(pdf, UNKNOWN_CATEGORICALS_DAILY)

    # Fill NaN in numeric features (TFT requires no NaN)
    all_reals = known_reals + unknown_reals + ["incident_count"]
    for c in all_reals:
        if c in pdf.columns:
            pdf[c] = pdf[c].fillna(pdf[c].median())

    # Cast categoricals to string
    for c in known_cats + unknown_cats:
        pdf[c] = pdf[c].astype(str)

    # Split by date
    train_end = pd.Timestamp(cfg["train_end"])
    val_end = pd.Timestamp(cfg["val_end"])

    train_cutoff_idx = pdf[pdf["date"] <= train_end]["time_idx"].max()
    val_cutoff_idx = pdf[pdf["date"] <= val_end]["time_idx"].max()

    max_encoder = TFT_MAX_ENCODER_DAILY
    max_prediction = 1

    logger.info(f"Known reals: {known_reals}")
    logger.info(f"Unknown reals: {len(unknown_reals)} features")

    # Create TimeSeriesDataSet
    training = TimeSeriesDataSet(
        pdf[pdf["time_idx"] <= train_cutoff_idx],
        time_idx="time_idx",
        target="incident_count",
        group_ids=["group"],
        max_encoder_length=max_encoder,
        max_prediction_length=max_prediction,
        time_varying_known_reals=known_reals,
        time_varying_known_categoricals=known_cats,
        time_varying_unknown_reals=["incident_count"] + unknown_reals,
        time_varying_unknown_categoricals=unknown_cats,
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        pdf[(pdf["time_idx"] > train_cutoff_idx - max_encoder) & (pdf["time_idx"] <= val_cutoff_idx)],
        stop_randomization=True,
    )

    # DataLoaders
    train_loader = training.to_dataloader(
        train=True, batch_size=TFT_BATCH_SIZE_DAILY, num_workers=0
    )
    val_loader = validation.to_dataloader(
        train=False, batch_size=TFT_BATCH_SIZE_DAILY, num_workers=0
    )

    logger.info(f"Training dataset: {len(training)} samples")
    logger.info(f"Validation dataset: {len(validation)} samples")

    # Model
    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=1e-3,
        hidden_size=32,
        attention_head_size=4,
        dropout=0.1,
        hidden_continuous_size=16,
        loss=QuantileLoss(),
        reduce_on_plateau_patience=5,
    )

    logger.info(f"TFT parameters: {sum(p.numel() for p in tft.parameters()):,}")

    # Trainer
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(model_dir),
        filename="daily_tft_best",
        monitor="val_loss",
        mode="min",
    )
    early_stop_cb = EarlyStopping(
        monitor="val_loss",
        patience=TFT_PATIENCE,
        mode="min",
    )

    trainer = L.Trainer(
        max_epochs=TFT_MAX_EPOCHS_DAILY,
        accelerator="auto",
        callbacks=[checkpoint_cb, early_stop_cb],
        enable_progress_bar=True,
        gradient_clip_val=0.1,
        log_every_n_steps=10,
        enable_model_summary=False,
    )

    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

    logger.info(f"Best val loss: {checkpoint_cb.best_model_score:.6f}")

    # Load best model
    best_tft = TemporalFusionTransformer.load_from_checkpoint(
        checkpoint_cb.best_model_path
    )

    # Predict on test set
    test_data = TimeSeriesDataSet.from_dataset(
        training,
        pdf[pdf["time_idx"] > val_cutoff_idx - max_encoder],
        stop_randomization=True,
    )
    test_loader = test_data.to_dataloader(
        train=False, batch_size=TFT_BATCH_SIZE_DAILY, num_workers=0
    )

    raw_predictions = best_tft.predict(test_loader, mode="raw", return_x=True)

    # QuantileLoss returns (n_samples, prediction_length, n_quantiles)
    # Use median prediction (quantile index 3 = 0.5 quantile)
    pred_tensor = raw_predictions.output["prediction"]
    y_pred = best_tft.predict(test_loader, mode="prediction").squeeze().cpu().numpy()

    # Get actual values
    actuals = torch.cat([y for x, (y, _) in iter(test_loader)])
    y_true = actuals.squeeze().cpu().numpy()

    # Get dates for test predictions
    test_dates = pdf[pdf["time_idx"] > val_cutoff_idx]["date"].values[: len(y_pred)]

    pd.DataFrame({
        "date": test_dates,
        "y_true": y_true[: len(test_dates)],
        "y_pred": y_pred[: len(test_dates)],
    }).to_csv(model_dir / "daily_test_predictions.csv", index=False)

    logger.info(f"Daily TFT test MAE: {np.mean(np.abs(y_true[:len(test_dates)] - y_pred[:len(test_dates)])):.2f}")

    # Variable importance from the Variable Selection Network
    try:
        interpretation = best_tft.interpret_output(
            raw_predictions.output, reduction="sum"
        )
        var_importance = {}
        for key in ["attention", "static_variables", "encoder_variables", "decoder_variables"]:
            if key in interpretation:
                val = interpretation[key]
                if isinstance(val, torch.Tensor):
                    var_importance[key] = val.cpu().tolist()
                elif isinstance(val, dict):
                    var_importance[key] = {
                        k: v.cpu().tolist() if isinstance(v, torch.Tensor) else v
                        for k, v in val.items()
                    }
        with open(model_dir / "daily_variable_importance.json", "w") as f:
            json.dump(var_importance, f, indent=2, default=str)
        logger.info("Variable importance saved.")
    except Exception as e:
        logger.warning(f"Could not extract variable importance: {e}")

    # Save training curves
    try:
        metrics_path = trainer.logger.log_dir + "/metrics.csv"
        metrics_df = pd.read_csv(metrics_path)
        train_losses = metrics_df.dropna(subset=["train_loss_epoch"])[["epoch", "train_loss_epoch"]].drop_duplicates("epoch")
        val_losses = metrics_df.dropna(subset=["val_loss"])[["epoch", "val_loss"]].drop_duplicates("epoch")
        curves = train_losses.merge(val_losses, on="epoch", how="outer").sort_values("epoch")
        curves_list = [
            {"epoch": int(r["epoch"]), "train_loss": r.get("train_loss_epoch"), "val_loss": r.get("val_loss")}
            for _, r in curves.iterrows()
        ]
        with open(model_dir / "daily_training_curves.json", "w") as f:
            json.dump(curves_list, f, indent=2)
    except Exception as e:
        logger.warning(f"Could not save training curves: {e}")

    logger.info(f"Daily TFT saved to {model_dir}")


def train_hourly_tft(city: str | None = None) -> None:
    """Train TFT on hourly by-geo data."""
    import lightning.pytorch as L
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.metrics import QuantileLoss

    city = city or CITY
    paths = city_paths(city)
    cfg = get_city_config(city)
    model_dir = paths["results_dir"] / "models" / "tft"

    model_dir.mkdir(parents=True, exist_ok=True)
    L.seed_everything(RANDOM_SEED)
    warnings.filterwarnings("ignore", ".*does not have many workers.*")

    logger.info("Training hourly TFT model...")

    df = pl.read_parquet(paths["processed_dir"] / "features_hourly_geo.parquet")
    pdf = df.to_pandas()
    pdf["hour"] = pd.to_datetime(pdf["hour"])

    # Sort by borough then hour
    pdf = pdf.sort_values(["borough", "hour"]).reset_index(drop=True)

    # Add time_idx per borough (must be contiguous integer per group)
    pdf["time_idx"] = pdf.groupby("borough").cumcount()
    pdf["incident_count"] = pdf["incident_count"].astype(float)

    # Cast booleans to string
    bool_cols = pdf.select_dtypes(include="bool").columns
    for c in bool_cols:
        pdf[c] = pdf[c].astype(str)

    pdf = pdf.dropna(subset=["incident_count"])

    # Filter columns
    known_reals = _filter_existing_cols(pdf, KNOWN_REALS_HOURLY)
    known_cats = _filter_existing_cols(pdf, KNOWN_CATEGORICALS_HOURLY)
    unknown_reals = _filter_existing_cols(pdf, UNKNOWN_REALS_HOURLY)

    # Fill NaN in numeric features
    all_reals = known_reals + unknown_reals + ["incident_count"]
    for c in all_reals:
        if c in pdf.columns:
            pdf[c] = pdf[c].fillna(pdf[c].median())

    for c in known_cats:
        pdf[c] = pdf[c].astype(str)
    pdf["borough"] = pdf["borough"].astype(str)

    # Split by date
    train_end = pd.Timestamp(cfg["train_end"] + " 23:59:59")
    val_end = pd.Timestamp(cfg["val_end"] + " 23:59:59")

    train_mask = pdf["hour"] <= train_end
    val_mask = (pdf["hour"] > train_end) & (pdf["hour"] <= val_end)

    train_cutoff_idx = pdf[train_mask].groupby("borough")["time_idx"].max().min()
    val_cutoff_idx = pdf[train_mask | val_mask].groupby("borough")["time_idx"].max().min()

    max_encoder = TFT_MAX_ENCODER_HOURLY
    max_prediction = 1

    logger.info(f"Train cutoff time_idx: {train_cutoff_idx}, Val cutoff: {val_cutoff_idx}")

    # Create TimeSeriesDataSet
    training = TimeSeriesDataSet(
        pdf[pdf["time_idx"] <= train_cutoff_idx],
        time_idx="time_idx",
        target="incident_count",
        group_ids=["borough"],
        max_encoder_length=max_encoder,
        max_prediction_length=max_prediction,
        static_categoricals=["borough"],
        time_varying_known_reals=known_reals,
        time_varying_known_categoricals=known_cats,
        time_varying_unknown_reals=["incident_count"] + unknown_reals,
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        pdf[
            (pdf["time_idx"] > train_cutoff_idx - max_encoder)
            & (pdf["time_idx"] <= val_cutoff_idx)
        ],
        stop_randomization=True,
    )

    train_loader = training.to_dataloader(
        train=True, batch_size=TFT_BATCH_SIZE_HOURLY, num_workers=0
    )
    val_loader = validation.to_dataloader(
        train=False, batch_size=TFT_BATCH_SIZE_HOURLY, num_workers=0
    )

    logger.info(f"Training: {len(training)} | Validation: {len(validation)}")

    # Model
    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=1e-3,
        hidden_size=32,
        attention_head_size=4,
        dropout=0.1,
        hidden_continuous_size=16,
        loss=QuantileLoss(),
        reduce_on_plateau_patience=5,
    )

    logger.info(f"TFT parameters: {sum(p.numel() for p in tft.parameters()):,}")

    checkpoint_cb = ModelCheckpoint(
        dirpath=str(model_dir),
        filename="hourly_tft_best",
        monitor="val_loss",
        mode="min",
    )
    early_stop_cb = EarlyStopping(
        monitor="val_loss",
        patience=TFT_PATIENCE,
        mode="min",
    )

    trainer = L.Trainer(
        max_epochs=TFT_MAX_EPOCHS_HOURLY,
        accelerator="auto",
        callbacks=[checkpoint_cb, early_stop_cb],
        enable_progress_bar=True,
        gradient_clip_val=0.1,
        log_every_n_steps=50,
        enable_model_summary=False,
    )

    trainer.fit(tft, train_dataloaders=train_loader, val_dataloaders=val_loader)

    logger.info(f"Best val loss: {checkpoint_cb.best_model_score:.6f}")

    # Load best and predict
    best_tft = TemporalFusionTransformer.load_from_checkpoint(
        checkpoint_cb.best_model_path
    )

    test_data = TimeSeriesDataSet.from_dataset(
        training,
        pdf[pdf["time_idx"] > val_cutoff_idx - max_encoder],
        stop_randomization=True,
    )
    test_loader = test_data.to_dataloader(
        train=False, batch_size=TFT_BATCH_SIZE_HOURLY, num_workers=0
    )

    raw_predictions = best_tft.predict(test_loader, mode="raw", return_x=True)
    y_pred = best_tft.predict(test_loader, mode="prediction").squeeze().cpu().numpy()

    actuals = torch.cat([y for x, (y, _) in iter(test_loader)])
    y_true = actuals.squeeze().cpu().numpy()

    # Get metadata
    test_pdf = pdf[pdf["time_idx"] > val_cutoff_idx]
    test_hours = test_pdf["hour"].values[: len(y_pred)]
    test_boroughs = test_pdf["borough"].values[: len(y_pred)]

    pd.DataFrame({
        "hour": test_hours,
        "borough": test_boroughs,
        "y_true": y_true[: len(test_hours)],
        "y_pred": y_pred[: len(test_hours)],
    }).to_csv(model_dir / "hourly_test_predictions.csv", index=False)

    logger.info(f"Hourly TFT test MAE: {np.mean(np.abs(y_true[:len(test_hours)] - y_pred[:len(test_hours)])):.2f}")

    # Variable importance
    try:
        interpretation = best_tft.interpret_output(
            raw_predictions.output, reduction="sum"
        )
        var_importance = {}
        for key in ["attention", "static_variables", "encoder_variables", "decoder_variables"]:
            if key in interpretation:
                val = interpretation[key]
                if isinstance(val, torch.Tensor):
                    var_importance[key] = val.cpu().tolist()
        with open(model_dir / "hourly_variable_importance.json", "w") as f:
            json.dump(var_importance, f, indent=2, default=str)
        logger.info("Variable importance saved.")
    except Exception as e:
        logger.warning(f"Could not extract variable importance: {e}")

    # Save training curves
    try:
        metrics_path = trainer.logger.log_dir + "/metrics.csv"
        metrics_df = pd.read_csv(metrics_path)
        train_losses = metrics_df.dropna(subset=["train_loss_epoch"])[["epoch", "train_loss_epoch"]].drop_duplicates("epoch")
        val_losses = metrics_df.dropna(subset=["val_loss"])[["epoch", "val_loss"]].drop_duplicates("epoch")
        curves = train_losses.merge(val_losses, on="epoch", how="outer").sort_values("epoch")
        curves_list = [
            {"epoch": int(r["epoch"]), "train_loss": r.get("train_loss_epoch"), "val_loss": r.get("val_loss")}
            for _, r in curves.iterrows()
        ]
        with open(model_dir / "hourly_training_curves.json", "w") as f:
            json.dump(curves_list, f, indent=2)
    except Exception as e:
        logger.warning(f"Could not save training curves: {e}")

    logger.info(f"Hourly TFT saved to {model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TFT EMS Forecasting")
    parser.add_argument(
        "--granularity",
        choices=["daily", "hourly"],
        required=True,
    )
    parser.add_argument("--city", default=None, help="City key (default: $CITY or nyc)")
    args = parser.parse_args()

    if args.granularity == "daily":
        train_daily_tft(city=args.city)
    else:
        train_hourly_tft(city=args.city)
