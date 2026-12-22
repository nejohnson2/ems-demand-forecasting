"""
XGBoost forecasting for EMS incidents.

Supports daily-citywide and hourly-by-geography. Includes Optuna
hyperparameter tuning, feature importance, and SHAP analysis.
Multi-city aware via city_paths().
"""
import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import polars as pl
import xgboost as xgb

from config.logging_config import setup_logging
from config.settings import (
    CITY,
    OPTUNA_N_TRIALS,
    RANDOM_SEED,
    XGBOOST_EARLY_STOPPING_ROUNDS,
    XGBOOST_NUM_BOOST_ROUND,
    XGBOOST_PARAMS,
    city_paths,
    get_city_config,
)
from src.models.splits import split_daily, split_hourly

logger = setup_logging("models.xgboost")

# Columns to exclude from features
NON_FEATURE_COLS = {
    "date",
    "hour",
    "incident_count",
    "borough",
    "borough_cat",
    "avg_dispatch_seconds",
    "avg_response_seconds",
    "severity_1_count",
    "severity_2_count",
    "severity_3_count",
    "severity_4_count",
    "severity_5_count",
    "severity_6_count",
    "severity_7_count",
    "severity_8_count",
    "severity_9_count",
}


def train_daily_xgboost(city: str | None = None) -> None:
    """Train XGBoost on daily citywide features."""
    city = city or CITY
    paths = city_paths(city)
    model_dir = paths["results_dir"] / "models" / "xgboost"
    model_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Training daily citywide XGBoost model for {city}...")

    df = pl.read_parquet(paths["processed_dir"] / "features_daily_citywide.parquet")
    pdf = df.to_pandas()

    # Define feature columns
    feature_cols = [c for c in pdf.columns if c not in NON_FEATURE_COLS]
    # Remove cols that are all NaN or non-numeric
    feature_cols = [
        c for c in feature_cols if pdf[c].dtype in ["float64", "int64", "bool", "int32", "float32"]
    ]

    logger.info(f"Features: {len(feature_cols)} columns")
    target_col = "incident_count"

    # Split
    splits = split_daily(pdf, city=city)
    X_train = splits["train"][feature_cols]
    y_train = splits["train"][target_col]
    X_val = splits["val"][feature_cols]
    y_val = splits["val"][target_col]
    X_test = splits["test"][feature_cols]
    y_test = splits["test"][target_col]

    # Drop rows with NaN target only (XGBoost handles NaN features natively)
    train_mask = y_train.notna()
    X_train = X_train[train_mask]
    y_train = y_train[train_mask]

    val_mask = y_val.notna()
    X_val = X_val[val_mask]
    y_val = y_val[val_mask]

    test_mask = y_test.notna()
    X_test = X_test[test_mask]
    y_test = y_test[test_mask]

    logger.info(
        f"Training samples: {len(X_train):,} | "
        f"Validation: {len(X_val):,} | Test: {len(X_test):,}"
    )

    # Optuna hyperparameter tuning
    logger.info(f"Starting Optuna HPO ({OPTUNA_N_TRIALS} trials)...")
    best_params = _run_optuna(X_train, y_train, X_val, y_val)

    # Train final model with best params
    logger.info("Training final model with best hyperparameters...")
    params = {**XGBOOST_PARAMS, **best_params}
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_cols)
    dtest = xgb.DMatrix(X_test, feature_names=feature_cols)

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=XGBOOST_NUM_BOOST_ROUND,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=XGBOOST_EARLY_STOPPING_ROUNDS,
        verbose_eval=100,
    )

    # Predictions
    test_pred = model.predict(dtest)
    val_pred = model.predict(dval)

    # Save predictions
    test_dates = splits["test"][test_mask]["date"]
    pd.DataFrame({
        "date": test_dates.values,
        "y_true": y_test.values,
        "y_pred": test_pred,
    }).to_csv(model_dir / "daily_test_predictions.csv", index=False)

    val_dates = splits["val"][val_mask]["date"]
    pd.DataFrame({
        "date": val_dates.values,
        "y_true": y_val.values,
        "y_pred": val_pred,
    }).to_csv(model_dir / "daily_val_predictions.csv", index=False)

    # Save model
    model.save_model(str(model_dir / "daily_model.json"))

    # Feature importance
    importance = model.get_score(importance_type="gain")
    sorted_importance = dict(
        sorted(importance.items(), key=lambda x: x[1], reverse=True)
    )
    with open(model_dir / "daily_feature_importance.json", "w") as f:
        json.dump(sorted_importance, f, indent=2)

    logger.info(f"Top 10 features by gain:")
    for feat, score in list(sorted_importance.items())[:10]:
        logger.info(f"  {feat}: {score:.2f}")

    # SHAP analysis
    _compute_shap(model, X_test, feature_cols, prefix="daily", model_dir=model_dir)

    # Save best params
    with open(model_dir / "daily_best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)

    logger.info(f"Daily XGBoost model saved to {model_dir}")


def train_hourly_xgboost(city: str | None = None) -> None:
    """Train global XGBoost on hourly by-geography features."""
    city = city or CITY
    paths = city_paths(city)
    model_dir = paths["results_dir"] / "models" / "xgboost"
    model_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Training hourly XGBoost model (global) for {city}...")

    df = pl.read_parquet(paths["processed_dir"] / "features_hourly_geo.parquet")

    # Encode geography (borough/station_area/district) as integer for XGBoost
    geo_col = "borough"
    if geo_col not in df.columns:
        # Fallback: find the geography column from the data
        for candidate in ["borough", "station_area", "first_in_district"]:
            if candidate in df.columns:
                geo_col = candidate
                break

    geo_map = {b: i for i, b in enumerate(df[geo_col].unique().sort().to_list())}
    df = df.with_columns(
        pl.col(geo_col).replace_strict(geo_map).cast(pl.Int32).alias("geo_id")
    )

    pdf = df.to_pandas()

    # Feature columns (include geo_id, exclude raw geography string)
    feature_cols = [
        c
        for c in pdf.columns
        if c not in (NON_FEATURE_COLS | {geo_col, "geo_id"})
        and pdf[c].dtype in ["float64", "int64", "bool", "int32", "float32"]
    ]
    feature_cols.append("geo_id")

    target_col = "incident_count"

    logger.info(f"Features: {len(feature_cols)} columns")

    # Split
    splits = split_hourly(pdf, city=city)
    X_train = splits["train"][feature_cols]
    y_train = splits["train"][target_col]
    X_val = splits["val"][feature_cols]
    y_val = splits["val"][target_col]
    X_test = splits["test"][feature_cols]
    y_test = splits["test"][target_col]

    # Drop NaN rows
    train_mask = y_train.notna() & X_train.notna().all(axis=1)
    X_train = X_train[train_mask]
    y_train = y_train[train_mask]

    val_mask = y_val.notna() & X_val.notna().all(axis=1)
    X_val = X_val[val_mask]
    y_val = y_val[val_mask]

    test_mask = y_test.notna() & X_test.notna().all(axis=1)
    X_test = X_test[test_mask]
    y_test = y_test[test_mask]

    logger.info(
        f"Training samples: {len(X_train):,} | "
        f"Validation: {len(X_val):,} | Test: {len(X_test):,}"
    )

    # Optuna HPO (fewer trials for larger dataset)
    n_trials = min(OPTUNA_N_TRIALS, 50)
    logger.info(f"Starting Optuna HPO ({n_trials} trials)...")
    best_params = _run_optuna(X_train, y_train, X_val, y_val, n_trials=n_trials)

    # Train final model
    logger.info("Training final model with best hyperparameters...")
    params = {**XGBOOST_PARAMS, **best_params}
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_cols)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_cols)
    dtest = xgb.DMatrix(X_test, feature_names=feature_cols)

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=XGBOOST_NUM_BOOST_ROUND,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=XGBOOST_EARLY_STOPPING_ROUNDS,
        verbose_eval=100,
    )

    # Predictions
    test_pred = model.predict(dtest)
    pd.DataFrame({
        "hour": splits["test"][test_mask]["hour"].values,
        "borough": splits["test"][test_mask][geo_col].values,
        "y_true": y_test.values,
        "y_pred": test_pred,
    }).to_csv(model_dir / "hourly_test_predictions.csv", index=False)

    # Save model and importance
    model.save_model(str(model_dir / "hourly_model.json"))

    importance = model.get_score(importance_type="gain")
    sorted_importance = dict(
        sorted(importance.items(), key=lambda x: x[1], reverse=True)
    )
    with open(model_dir / "hourly_feature_importance.json", "w") as f:
        json.dump(sorted_importance, f, indent=2)

    # Save geography mapping
    with open(model_dir / "geo_mapping.json", "w") as f:
        json.dump(geo_map, f, indent=2)

    with open(model_dir / "hourly_best_params.json", "w") as f:
        json.dump(best_params, f, indent=2)

    logger.info(f"Hourly XGBoost model saved to {model_dir}")


def _run_optuna(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int | None = None,
) -> dict:
    """Run Optuna hyperparameter search."""
    if n_trials is None:
        n_trials = OPTUNA_N_TRIALS

    feature_names = list(X_train.columns)
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
    dval = xgb.DMatrix(X_val, label=y_val, feature_names=feature_names)

    def objective(trial):
        params = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "seed": RANDOM_SEED,
            "tree_method": "hist",
        }

        model = xgb.train(
            params,
            dtrain,
            num_boost_round=1000,
            evals=[(dval, "val")],
            early_stopping_rounds=30,
            verbose_eval=False,
        )

        preds = model.predict(dval)
        rmse = np.sqrt(np.mean((y_val.values - preds) ** 2))
        return rmse

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)

    logger.info(f"Best RMSE: {study.best_value:.4f}")
    logger.info(f"Best params: {study.best_params}")

    return study.best_params


def _compute_shap(
    model: xgb.Booster,
    X: pd.DataFrame,
    feature_names: list[str],
    prefix: str,
    model_dir: Path | None = None,
) -> None:
    """Compute and save SHAP values."""
    if model_dir is None:
        logger.warning("No model_dir provided, skipping SHAP save")
        return

    try:
        import shap

        logger.info("Computing SHAP values...")
        # Use a sample for large datasets
        sample_size = min(5000, len(X))
        X_sample = X.sample(n=sample_size, random_state=RANDOM_SEED)

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)

        # Save mean absolute SHAP values
        mean_shap = np.abs(shap_values).mean(axis=0)
        shap_importance = dict(zip(feature_names, mean_shap.tolist()))
        shap_importance = dict(
            sorted(shap_importance.items(), key=lambda x: x[1], reverse=True)
        )

        with open(model_dir / f"{prefix}_shap_importance.json", "w") as f:
            json.dump(shap_importance, f, indent=2)

        # Save raw SHAP values for plotting
        np.savez(
            model_dir / f"{prefix}_shap_values.npz",
            shap_values=shap_values,
            feature_names=np.array(feature_names),
            X_sample=X_sample.values,
        )

        logger.info(f"SHAP values saved ({sample_size} samples)")

    except ImportError:
        logger.warning("shap package not installed, skipping SHAP analysis")
    except Exception as e:
        logger.warning(f"SHAP computation failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XGBoost EMS Forecasting")
    parser.add_argument(
        "--granularity",
        choices=["daily", "hourly"],
        required=True,
        help="Forecasting granularity",
    )
    parser.add_argument(
        "--city",
        default=None,
        help="City key (nyc/sf/la). Defaults to CITY env var.",
    )
    args = parser.parse_args()

    if args.granularity == "daily":
        train_daily_xgboost(city=args.city)
    else:
        train_hourly_xgboost(city=args.city)
