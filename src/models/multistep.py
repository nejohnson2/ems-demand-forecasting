"""
Multi-horizon recursive forecasting evaluation for daily citywide models.

For each origin date t in the test set, forecasts t+1, t+2, ..., t+h
recursively:
  - h=1: standard one-step-ahead with actual lag features
  - h>1: substitute lag_1..lag_(h-1) with model predictions from prior
    steps and update rolling means accordingly

Models evaluated:
  - OLS (refit on train data — fast)
  - XGBoost (loaded from saved artifact)
  - SARIMAX (native multi-step via .forecast(steps=h))
"""
import argparse
import json
import logging

import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

from config.logging_config import setup_logging
from config.settings import CITY, RANDOM_SEED, XGBOOST_PARAMS, city_paths, get_city_config
from src.models.splits import split_daily

logger = setup_logging("models.multistep")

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

# SARIMAX exogenous features (must match sarimax_model.py)
SARIMAX_EXOG_FEATURES = [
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


# ── Metrics ───────────────────────────────────────────────────────
def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """Compute standard forecasting metrics."""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}

    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    nonzero = np.abs(y_true) > 0.5
    if nonzero.sum() > 0:
        mape = float(
            np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
        )
    else:
        mape = np.nan

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE": round(mape, 2),
        "R2": round(r2, 4),
    }


# ── Recursive forecasting helpers ─────────────────────────────────
def _get_lag_cols(feature_cols: list[str]) -> list[str]:
    """Return lag feature column names sorted by lag order (lag_1, lag_2, ...)."""
    lag_cols = [c for c in feature_cols if c.startswith("lag_")]
    lag_cols.sort(key=lambda c: int(c.split("_")[1]))
    return lag_cols


def _recursive_forecast_tabular(
    model_predict_fn,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    horizon: int,
    origin_step: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Rolling-origin recursive forecast for tabular models (OLS, XGBoost).

    For h=1, uses actual features directly (standard one-step-ahead).
    For h>1, subsamples every ``origin_step`` test dates as origins,
    then recursively updates lag features with prior predictions.

    Returns (y_true, y_pred) arrays for the h-step-ahead predictions.
    """
    lag_cols = _get_lag_cols(feature_cols)
    rolling_mean_col = "rolling_mean_7d" if "rolling_mean_7d" in feature_cols else None

    if horizon == 1:
        # One-step: just predict on actual test features
        X = test_df[feature_cols].values
        y_true = test_df["incident_count"].values
        y_pred = model_predict_fn(X)
        return y_true, y_pred

    # Multi-step: rolling origin evaluation
    y_true_list = []
    y_pred_list = []
    n_test = len(test_df)

    for origin_idx in range(0, n_test - horizon, origin_step):
        # Predictions accumulated for this origin
        step_preds = []

        for step in range(1, horizon + 1):
            target_idx = origin_idx + step
            if target_idx >= n_test:
                break

            row = test_df.iloc[target_idx][feature_cols].copy()

            # Replace lag features with prior predictions
            for lag_i, lag_col in enumerate(lag_cols):
                pred_step = step - (lag_i + 1)  # which prior step fills this lag
                if 0 <= pred_step < len(step_preds):
                    row[lag_col] = step_preds[pred_step]
                elif pred_step < 0:
                    # This lag refers to data before the forecast window — keep actual
                    pass

            # Approximate rolling_mean_7d update: blend in predictions
            if rolling_mean_col is not None and len(step_preds) > 0:
                n_pred = min(len(step_preds), 7)
                # Replace latest n_pred of the 7-day window with predictions
                original_mean = row[rolling_mean_col]
                pred_mean = np.mean(step_preds[-n_pred:])
                weight = n_pred / 7.0
                row[rolling_mean_col] = (1 - weight) * original_mean + weight * pred_mean

            pred = model_predict_fn(row.values.reshape(1, -1))
            step_preds.append(float(pred[0]) if hasattr(pred, "__len__") else float(pred))

        # Record only the h-step-ahead prediction
        final_idx = origin_idx + horizon
        if final_idx < n_test and len(step_preds) == horizon:
            y_true_list.append(test_df.iloc[final_idx]["incident_count"])
            y_pred_list.append(step_preds[-1])

    return np.array(y_true_list), np.array(y_pred_list)


# ── Model loaders / predictors ────────────────────────────────────
def _prepare_ols(
    train_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple:
    """Refit OLS on training data and return predict function + scaler."""
    target_col = "incident_count"

    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].copy()

    mask = y_train.notna() & X_train.notna().all(axis=1)
    X_train = X_train[mask]
    y_train = y_train[mask]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index
    )
    X_scaled.insert(0, "const", 1.0)

    ols_model = sm.OLS(y_train, X_scaled).fit()
    logger.info(f"OLS refit — R²: {ols_model.rsquared:.4f}")

    def predict_fn(X: np.ndarray) -> np.ndarray:
        X_s = scaler.transform(X)
        X_df = pd.DataFrame(X_s, columns=feature_cols)
        X_df.insert(0, "const", 1.0)
        return ols_model.predict(X_df).values

    return predict_fn, scaler


def _prepare_xgboost(
    model_path: str,
    feature_cols: list[str],
) -> callable:
    """Load saved XGBoost model and return predict function."""
    booster = xgb.Booster()
    booster.load_model(model_path)
    logger.info(f"XGBoost model loaded from {model_path}")

    def predict_fn(X: np.ndarray) -> np.ndarray:
        dmat = xgb.DMatrix(X, feature_names=feature_cols)
        return booster.predict(dmat)

    return predict_fn


def _forecast_sarimax_multistep(
    train_val_y: np.ndarray,
    train_val_exog: np.ndarray | None,
    test_df: pd.DataFrame,
    exog_cols: list[str],
    order: tuple,
    seasonal_order: tuple,
    horizon: int,
    origin_step: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Use SARIMAX native multi-step forecasting.

    For h=1, forecasts one step ahead from each test point.
    For h>1, uses rolling origin with .forecast(steps=h).
    """
    # Fit SARIMAX on train+val
    exog_train = train_val_exog if train_val_exog is not None else None
    logger.info(
        f"Fitting SARIMAX{order}x{seasonal_order} on "
        f"{len(train_val_y):,} obs for horizon={horizon}..."
    )
    model = SARIMAX(
        train_val_y,
        exog=exog_train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    results = model.fit(disp=False, maxiter=500)

    test_exog = test_df[exog_cols].values if exog_cols else None
    n_test = len(test_df)
    y_test = test_df["incident_count"].values

    if horizon == 1:
        # One-step-ahead: use native forecast for full test set
        forecast = results.forecast(steps=n_test, exog=test_exog)
        return y_test, forecast

    # Multi-step: rolling origin
    y_true_list = []
    y_pred_list = []

    for origin_idx in range(0, n_test - horizon, origin_step):
        # Extend model with observations up to origin
        if origin_idx > 0:
            # Append observed data up to origin point
            pass  # We use the full train+val model and offset into test

        exog_future = (
            test_exog[origin_idx + 1 : origin_idx + horizon + 1]
            if test_exog is not None
            else None
        )
        if exog_future is not None and len(exog_future) < horizon:
            continue

        # Extend results with test data up to origin_idx
        y_observed = y_test[: origin_idx + 1]
        exog_observed = test_exog[: origin_idx + 1] if test_exog is not None else None

        try:
            updated = results.apply(
                np.concatenate([train_val_y, y_observed]),
                exog=np.vstack([exog_train, exog_observed]) if exog_train is not None else None,
            )
            fc = updated.forecast(steps=horizon, exog=exog_future)
            final_idx = origin_idx + horizon
            if final_idx < n_test:
                y_true_list.append(y_test[final_idx])
                y_pred_list.append(fc[-1])
        except Exception as e:
            logger.debug(f"SARIMAX forecast failed at origin {origin_idx}: {e}")
            continue

    return np.array(y_true_list), np.array(y_pred_list)


# ── Main evaluation ───────────────────────────────────────────────
def evaluate_multistep(city: str | None = None, horizons: list[int] | None = None) -> None:
    """Run multi-horizon recursive forecasting evaluation."""
    city = city or CITY
    horizons = horizons or [1, 3, 7]
    paths = city_paths(city)
    cfg = get_city_config(city)

    eval_dir = paths["results_dir"] / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    model_dir = paths["results_dir"] / "models"

    logger.info(f"Multi-step evaluation for {city}, horizons={horizons}")

    # ── Load and split data ───────────────────────────────────────
    feat_path = paths["processed_dir"] / "features_daily_citywide.parquet"
    df = pl.read_parquet(feat_path)
    pdf = df.to_pandas()

    feature_cols = [
        c for c in pdf.columns
        if c not in NON_FEATURE_COLS
        and pdf[c].dtype in ["float64", "int64", "bool", "int32", "float32"]
    ]

    splits = split_daily(pdf, city=city)
    train_df = splits["train"].copy()
    val_df = splits["val"].copy()
    test_df = splits["test"].copy()

    # Clean NaN rows from test
    all_check = feature_cols + ["incident_count"]
    test_mask = test_df[all_check].notna().all(axis=1)
    test_clean = test_df[test_mask].reset_index(drop=True)
    logger.info(f"Test set: {len(test_clean):,} rows (after NaN removal)")

    # Clean train for OLS refit
    train_mask = train_df[all_check].notna().all(axis=1)
    train_clean = train_df[train_mask].reset_index(drop=True)

    results = []
    max_horizon = max(horizons)

    # ── OLS ────────────────────────────────────────────────────────
    logger.info("Preparing OLS model...")
    try:
        ols_predict, ols_scaler = _prepare_ols(train_clean, feature_cols)
        for h in horizons:
            logger.info(f"  OLS horizon={h}...")
            y_true, y_pred = _recursive_forecast_tabular(
                ols_predict, test_clean, feature_cols, horizon=h
            )
            metrics = _compute_metrics(y_true, y_pred)
            results.append({"city": city, "model": "OLS", "horizon": h, **metrics})
            logger.info(f"  OLS h={h}: MAE={metrics['MAE']}, RMSE={metrics['RMSE']}")
    except Exception as e:
        logger.warning(f"OLS evaluation failed: {e}")

    # ── XGBoost ───────────────────────────────────────────────────
    xgb_model_path = model_dir / "xgboost" / "daily_model.json"
    if xgb_model_path.exists():
        logger.info("Preparing XGBoost model...")
        try:
            xgb_predict = _prepare_xgboost(str(xgb_model_path), feature_cols)
            for h in horizons:
                logger.info(f"  XGBoost horizon={h}...")
                y_true, y_pred = _recursive_forecast_tabular(
                    xgb_predict, test_clean, feature_cols, horizon=h
                )
                metrics = _compute_metrics(y_true, y_pred)
                results.append({"city": city, "model": "XGBoost", "horizon": h, **metrics})
                logger.info(
                    f"  XGBoost h={h}: MAE={metrics['MAE']}, RMSE={metrics['RMSE']}"
                )
        except Exception as e:
            logger.warning(f"XGBoost evaluation failed: {e}")
    else:
        logger.warning(f"XGBoost model not found at {xgb_model_path}")

    # ── SARIMAX ───────────────────────────────────────────────────
    sarimax_order_path = model_dir / "sarimax" / "daily_order.json"
    if sarimax_order_path.exists():
        logger.info("Preparing SARIMAX model...")
        try:
            with open(sarimax_order_path) as f:
                order_info = json.load(f)
            order = tuple(order_info["order"])
            seasonal_order = tuple(order_info["seasonal_order"])

            # Exogenous features present in data
            exog_cols = [c for c in SARIMAX_EXOG_FEATURES if c in pdf.columns]

            # Build train+val arrays
            train_val_df = pd.concat([train_clean, val_df], ignore_index=True)
            tv_mask = train_val_df[["incident_count"] + exog_cols].notna().all(axis=1)
            train_val_clean = train_val_df[tv_mask].reset_index(drop=True)
            train_val_y = train_val_clean["incident_count"].values
            train_val_exog = train_val_clean[exog_cols].values if exog_cols else None

            for h in horizons:
                logger.info(f"  SARIMAX horizon={h}...")
                y_true, y_pred = _forecast_sarimax_multistep(
                    train_val_y=train_val_y,
                    train_val_exog=train_val_exog,
                    test_df=test_clean,
                    exog_cols=exog_cols,
                    order=order,
                    seasonal_order=seasonal_order,
                    horizon=h,
                )
                metrics = _compute_metrics(y_true, y_pred)
                results.append({"city": city, "model": "SARIMAX", "horizon": h, **metrics})
                logger.info(
                    f"  SARIMAX h={h}: MAE={metrics['MAE']}, RMSE={metrics['RMSE']}"
                )
        except Exception as e:
            logger.warning(f"SARIMAX evaluation failed: {e}")
    else:
        logger.warning(f"SARIMAX order file not found at {sarimax_order_path}")

    # ── Save results ──────────────────────────────────────────────
    if results:
        out_df = pd.DataFrame(results)
        out_path = eval_dir / "multistep_daily.csv"
        out_df.to_csv(out_path, index=False)
        logger.info(f"\nMulti-step results:\n{out_df.to_string(index=False)}")
        logger.info(f"Results saved to {out_path}")
    else:
        logger.warning("No multi-step results produced.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-horizon recursive forecasting evaluation"
    )
    parser.add_argument(
        "--city",
        default=None,
        help="City key (nyc/sf/la). Defaults to CITY env var.",
    )
    parser.add_argument(
        "--horizons",
        default="1,3,7",
        help="Comma-separated forecast horizons (default: 1,3,7)",
    )
    args = parser.parse_args()

    horizon_list = [int(h.strip()) for h in args.horizons.split(",")]
    evaluate_multistep(city=args.city, horizons=horizon_list)
