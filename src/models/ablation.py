"""
Feature ablation study for daily citywide EMS incident prediction.

Quantifies the contribution of different feature groups (lag/rolling,
exogenous, calendar, weather) to OLS and XGBoost prediction accuracy.
The "full" feature set references existing saved results rather than
retraining.
"""
import argparse
import json
import re

import numpy as np
import optuna
import pandas as pd
import polars as pl
import statsmodels.api as sm
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

from config.logging_config import setup_logging
from config.settings import (
    CITY,
    RANDOM_SEED,
    XGBOOST_EARLY_STOPPING_ROUNDS,
    XGBOOST_NUM_BOOST_ROUND,
    XGBOOST_PARAMS,
    city_paths,
    get_city_config,
)
from src.models.splits import split_daily

logger = setup_logging("models.ablation")

# ── Columns excluded from features (must match other model scripts) ──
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

# ── Calendar feature names ───────────────────────────────────────────
CALENDAR_COLS = [
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "is_federal_holiday",
    "is_nyc_event",
    "is_holiday_eve",
    "is_day_after_holiday",
    "sin_annual",
    "cos_annual",
    "sin_weekly",
    "cos_weekly",
    "month",
    "quarter",
    "day_of_year",
    "daylight_hours",
    "years_since_start",
]

# ── Weather feature names ────────────────────────────────────────────
WEATHER_COLS = [
    "tmax",
    "tmin",
    "tavg",
    "prcp",
    "snow",
    "snwd",
    "awnd",
    "temp_range",
    "is_rain",
    "is_snow",
]


# ── Helpers ──────────────────────────────────────────────────────────

def _is_lag_rolling(col: str) -> bool:
    """Return True if the column is a lag, rolling, or expanding mean feature."""
    return (
        col.startswith("lag_")
        or col.startswith("rolling_")
        or col == "expanding_mean"
    )


def _filter_existing(candidates: list[str], available: list[str]) -> list[str]:
    """Return only those candidates that exist in available columns."""
    available_set = set(available)
    return [c for c in candidates if c in available_set]


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    seasonal_period: int = 7,
) -> dict:
    """Compute standard forecasting metrics (MAE, RMSE, MAPE, MASE, R2)."""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    # MAPE (avoid division by near-zero values)
    nonzero = np.abs(y_true) > 0.5
    mape = float(
        np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
    )

    # R-squared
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
        "R2": round(r2, 4),
    }


def _run_optuna_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 30,
) -> dict:
    """Run Optuna hyperparameter search (reduced trials for ablation)."""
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

    logger.info(f"  Optuna best RMSE: {study.best_value:.4f}")
    logger.info(f"  Optuna best params: {study.best_params}")

    return study.best_params


# ── Core training functions ──────────────────────────────────────────

def _train_ols(
    feature_cols: list[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Train OLS on the given feature subset and return metrics."""
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train[feature_cols]),
        columns=feature_cols,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test[feature_cols]),
        columns=feature_cols,
        index=X_test.index,
    )

    # Add constant
    X_train_ols = X_train_scaled.copy()
    X_train_ols.insert(0, "const", 1.0)
    X_test_ols = X_test_scaled.copy()
    X_test_ols.insert(0, "const", 1.0)

    ols_model = sm.OLS(y_train, X_train_ols).fit()
    y_pred = ols_model.predict(X_test_ols).values

    metrics = _compute_metrics(y_test.values, y_pred, seasonal_period=7)
    logger.info(
        f"  OLS  -- MAE: {metrics['MAE']}, RMSE: {metrics['RMSE']}, "
        f"MAPE: {metrics['MAPE']}, R2: {metrics['R2']}"
    )
    return metrics


def _train_xgboost(
    feature_cols: list[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Train XGBoost with Optuna HPO on the given feature subset and return metrics."""
    best_params = _run_optuna_ablation(
        X_train[feature_cols], y_train, X_val[feature_cols], y_val, n_trials=30
    )

    params = {**XGBOOST_PARAMS, **best_params}
    dtrain = xgb.DMatrix(
        X_train[feature_cols], label=y_train, feature_names=feature_cols
    )
    dval = xgb.DMatrix(
        X_val[feature_cols], label=y_val, feature_names=feature_cols
    )
    dtest = xgb.DMatrix(X_test[feature_cols], feature_names=feature_cols)

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=XGBOOST_NUM_BOOST_ROUND,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=XGBOOST_EARLY_STOPPING_ROUNDS,
        verbose_eval=False,
    )

    y_pred = model.predict(dtest)
    metrics = _compute_metrics(y_test.values, y_pred, seasonal_period=7)
    logger.info(
        f"  XGB  -- MAE: {metrics['MAE']}, RMSE: {metrics['RMSE']}, "
        f"MAPE: {metrics['MAPE']}, R2: {metrics['R2']}"
    )
    return metrics


# ── Main ablation runner ─────────────────────────────────────────────

def run_ablation(city: str | None = None) -> None:
    """Run feature ablation study on daily citywide data."""
    city = city or CITY
    paths = city_paths(city)
    cfg = get_city_config(city)
    eval_dir = paths["results_dir"] / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting feature ablation study for {city}...")

    # ── Load data ────────────────────────────────────────────────
    feat_path = paths["processed_dir"] / "features_daily_citywide.parquet"
    logger.info(f"Loading features from {feat_path}")
    df = pl.read_parquet(feat_path)
    pdf = df.to_pandas()

    # All numeric feature columns
    all_feature_cols = [
        c
        for c in pdf.columns
        if c not in NON_FEATURE_COLS
        and pdf[c].dtype in ["float64", "int64", "bool", "int32", "float32"]
    ]
    target_col = "incident_count"

    logger.info(f"Total numeric feature columns: {len(all_feature_cols)}")

    # ── Temporal split ───────────────────────────────────────────
    splits = split_daily(pdf, city=city)
    X_train_raw = splits["train"][all_feature_cols].copy()
    y_train_raw = splits["train"][target_col].copy()
    X_val_raw = splits["val"][all_feature_cols].copy()
    y_val_raw = splits["val"][target_col].copy()
    X_test_raw = splits["test"][all_feature_cols].copy()
    y_test_raw = splits["test"][target_col].copy()

    # Drop rows with NaN target, fill NaN features with training median
    train_mask = y_train_raw.notna()
    X_train = X_train_raw[train_mask]
    y_train = y_train_raw[train_mask]
    train_medians = X_train.median()
    X_train = X_train.fillna(train_medians)

    val_mask = y_val_raw.notna()
    X_val = X_val_raw[val_mask].fillna(train_medians)
    y_val = y_val_raw[val_mask]

    test_mask = y_test_raw.notna()
    X_test = X_test_raw[test_mask].fillna(train_medians)
    y_test = y_test_raw[test_mask]

    logger.info(
        f"Samples after NaN removal -- Train: {len(X_train):,} | "
        f"Val: {len(X_val):,} | Test: {len(X_test):,}"
    )

    # ── Define feature subsets ───────────────────────────────────
    lag_rolling_cols = [c for c in all_feature_cols if _is_lag_rolling(c)]
    exogenous_cols = [c for c in all_feature_cols if not _is_lag_rolling(c)]
    calendar_cols = _filter_existing(CALENDAR_COLS, all_feature_cols)
    weather_cols = _filter_existing(WEATHER_COLS, all_feature_cols)

    feature_subsets = {
        "full": all_feature_cols,
        "lag_rolling": lag_rolling_cols,
        "exogenous": exogenous_cols,
        "calendar_only": calendar_cols,
        "weather_only": weather_cols,
    }

    for name, cols in feature_subsets.items():
        logger.info(f"Feature set '{name}': {len(cols)} features")

    # ── Collect results ──────────────────────────────────────────
    results = []

    # ── "full" feature set: load existing metrics ────────────────
    logger.info("Loading existing 'full' model metrics...")
    for model_name, json_name in [
        ("XGBoost", "xgboost_daily_metrics.json"),
        ("OLS", "ols_daily_metrics.json"),
    ]:
        metrics_path = eval_dir / json_name
        if metrics_path.exists():
            with open(metrics_path) as f:
                m = json.load(f)
            results.append({
                "city": city,
                "model": model_name,
                "feature_set": "full",
                "n_features": len(all_feature_cols),
                "MAE": m.get("MAE"),
                "RMSE": m.get("RMSE"),
                "MAPE": m.get("MAPE"),
                "R2": m.get("R2"),
            })
            logger.info(f"  Loaded {model_name} full metrics from {metrics_path}")
        else:
            logger.warning(f"  {model_name} full metrics not found at {metrics_path}")

    # ── Train on each subset (except "full") ─────────────────────
    for subset_name, subset_cols in feature_subsets.items():
        if subset_name == "full":
            continue

        if len(subset_cols) == 0:
            logger.warning(f"Skipping '{subset_name}' -- no features available")
            continue

        logger.info(
            f"Training ablation models for '{subset_name}' "
            f"({len(subset_cols)} features)..."
        )

        # -- OLS --
        logger.info(f"  Fitting OLS for '{subset_name}'...")
        ols_metrics = _train_ols(subset_cols, X_train, y_train, X_test, y_test)
        results.append({
            "city": city,
            "model": "OLS",
            "feature_set": subset_name,
            "n_features": len(subset_cols),
            **ols_metrics,
        })

        # -- XGBoost --
        logger.info(f"  Fitting XGBoost for '{subset_name}'...")
        xgb_metrics = _train_xgboost(
            subset_cols, X_train, y_train, X_val, y_val, X_test, y_test
        )
        results.append({
            "city": city,
            "model": "XGBoost",
            "feature_set": subset_name,
            "n_features": len(subset_cols),
            **xgb_metrics,
        })

    # ── Save results ─────────────────────────────────────────────
    results_df = pd.DataFrame(results)
    out_path = eval_dir / "ablation_daily.csv"
    results_df.to_csv(out_path, index=False)

    logger.info(f"Ablation results saved to {out_path}")
    logger.info(f"\n{results_df.to_string(index=False)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Feature ablation study for daily citywide prediction"
    )
    parser.add_argument(
        "--city",
        default=None,
        help="City key (nyc/sf/la). Defaults to CITY env var.",
    )
    args = parser.parse_args()
    run_ablation(city=args.city)
