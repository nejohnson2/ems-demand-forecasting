"""
Regression models for explanatory analysis of EMS incident drivers.

OLS regression provides full statistical inference (coefficients, p-values,
confidence intervals, VIF). Lasso performs automated feature selection.
A refined OLS is refit on Lasso-selected features for clean inference.
"""
import argparse
import json

import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import Lasso, LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from config.logging_config import setup_logging
from config.settings import CITY, RANDOM_SEED, city_paths, get_city_config
from src.models.splits import split_daily, split_hourly

logger = setup_logging("models.regression")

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


def train_daily_regression(city: str | None = None) -> None:
    """Train OLS + Lasso on daily citywide features."""
    city = city or CITY
    paths = city_paths(city)
    model_dir = paths["results_dir"] / "models" / "regression"
    model_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Training daily citywide regression models...")

    df = pl.read_parquet(paths["processed_dir"] / "features_daily_citywide.parquet")
    pdf = df.to_pandas()

    feature_cols = [
        c for c in pdf.columns
        if c not in NON_FEATURE_COLS
        and pdf[c].dtype in ["float64", "int64", "bool", "int32", "float32"]
    ]
    target_col = "incident_count"

    # Split
    splits = split_daily(pdf, city=city)
    X_train = splits["train"][feature_cols].copy()
    y_train = splits["train"][target_col].copy()
    X_val = splits["val"][feature_cols].copy()
    y_val = splits["val"][target_col].copy()
    X_test = splits["test"][feature_cols].copy()
    y_test = splits["test"][target_col].copy()

    # Drop rows with NaN target, fill NaN features with training median
    train_mask = y_train.notna()
    X_train = X_train[train_mask]
    y_train = y_train[train_mask]
    train_medians = X_train.median()
    X_train = X_train.fillna(train_medians)

    val_mask = y_val.notna()
    X_val = X_val[val_mask].fillna(train_medians)
    y_val = y_val[val_mask]

    test_mask = y_test.notna()
    X_test_clean = X_test[test_mask].fillna(train_medians)
    y_test_clean = y_test[test_mask]

    logger.info(
        f"Training samples: {len(X_train):,} | "
        f"Validation: {len(X_val):,} | Test: {len(X_test_clean):,}"
    )

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index
    )
    X_val_scaled = pd.DataFrame(
        scaler.transform(X_val), columns=feature_cols, index=X_val.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_clean), columns=feature_cols, index=X_test_clean.index
    )

    # ── OLS Regression ───────────────────────────────────────────
    logger.info("Fitting OLS regression...")
    # Explicitly add constant column to avoid detection issues
    X_train_ols = X_train_scaled.copy()
    X_train_ols.insert(0, "const", 1.0)
    X_test_ols = X_test_scaled.copy()
    X_test_ols.insert(0, "const", 1.0)

    ols_model = sm.OLS(y_train, X_train_ols).fit()

    # Save full summary
    with open(model_dir / "daily_ols_summary.txt", "w") as f:
        f.write(ols_model.summary().as_text())
    logger.info(f"OLS R²: {ols_model.rsquared:.4f}, Adj R²: {ols_model.rsquared_adj:.4f}")

    # Extract coefficients table
    coef_df = pd.DataFrame({
        "feature": ols_model.params.index,
        "coef": ols_model.params.values,
        "std_err": ols_model.bse.values,
        "t_stat": ols_model.tvalues.values,
        "p_value": ols_model.pvalues.values,
        "ci_lower": ols_model.conf_int()[0].values,
        "ci_upper": ols_model.conf_int()[1].values,
    })
    coef_df["significant"] = coef_df["p_value"] < 0.05
    coef_df = coef_df[coef_df["feature"] != "const"]  # Exclude intercept for feature analysis
    coef_df = coef_df.sort_values("p_value")
    coef_df.to_csv(model_dir / "daily_coefficients.csv", index=False)

    n_sig = coef_df["significant"].sum()
    logger.info(f"OLS: {n_sig}/{len(coef_df)} features significant at p<0.05")

    # Feature importance (absolute standardized coefficients)
    importance = dict(zip(
        coef_df["feature"],
        np.abs(coef_df["coef"]).tolist()
    ))
    importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
    with open(model_dir / "daily_feature_importance.json", "w") as f:
        json.dump(importance, f, indent=2)

    # VIF analysis
    logger.info("Computing VIF scores...")
    vif_data = []
    for i, col in enumerate(feature_cols):
        try:
            vif_val = variance_inflation_factor(X_train_scaled.values, i)
            vif_data.append({"feature": col, "vif": round(float(vif_val), 2)})
        except Exception:
            vif_data.append({"feature": col, "vif": float("inf")})
    vif_df = pd.DataFrame(vif_data).sort_values("vif", ascending=False)
    vif_df.to_csv(model_dir / "daily_vif.csv", index=False)

    high_vif = vif_df[vif_df["vif"] > 10]
    logger.info(f"VIF: {len(high_vif)} features with VIF > 10 (multicollinearity)")

    # OLS predictions
    ols_pred = ols_model.predict(X_test_ols)
    pd.DataFrame({
        "date": splits["test"][test_mask]["date"].values,
        "y_true": y_test_clean.values,
        "y_pred": ols_pred.values,
    }).to_csv(model_dir / "daily_test_predictions.csv", index=False)

    # ── Lasso Regression ─────────────────────────────────────────
    logger.info("Fitting Lasso with cross-validation...")
    # Tune alpha on training data only with temporal CV
    tscv = TimeSeriesSplit(n_splits=5)
    lasso = LassoCV(cv=tscv, random_state=RANDOM_SEED, max_iter=10000)
    lasso.fit(X_train_scaled, y_train)

    # Refit on train+val with fixed alpha for final predictions
    X_lasso = pd.concat([X_train_scaled, X_val_scaled])
    y_lasso = pd.concat([y_train, y_val])
    lasso_final = Lasso(alpha=lasso.alpha_, max_iter=10000)
    lasso_final.fit(X_lasso, y_lasso)

    logger.info(f"Lasso best alpha (from temporal CV on train): {lasso.alpha_:.6f}")

    # Selected features (from final model trained on train+val)
    lasso_coefs = pd.Series(lasso_final.coef_, index=feature_cols)
    selected = lasso_coefs[lasso_coefs != 0]
    eliminated = lasso_coefs[lasso_coefs == 0]

    logger.info(f"Lasso: {len(selected)}/{len(feature_cols)} features selected")
    logger.info(f"Lasso eliminated: {list(eliminated.index)}")

    # Save Lasso results
    lasso_coef_df = pd.DataFrame({
        "feature": selected.index,
        "coef": selected.values,
        "abs_coef": np.abs(selected.values),
    }).sort_values("abs_coef", ascending=False)
    lasso_coef_df.to_csv(model_dir / "daily_lasso_coefficients.csv", index=False)

    with open(model_dir / "daily_lasso_selected_features.json", "w") as f:
        json.dump(list(selected.index), f, indent=2)

    # Lasso predictions
    lasso_pred = lasso_final.predict(X_test_scaled)
    pd.DataFrame({
        "date": splits["test"][test_mask]["date"].values,
        "y_true": y_test_clean.values,
        "y_pred": lasso_pred,
    }).to_csv(model_dir / "daily_test_predictions_lasso.csv", index=False)

    # ── Refined OLS (Lasso-selected features only) ───────────────
    if len(selected) > 0:
        logger.info(f"Refitting OLS on {len(selected)} Lasso-selected features...")
        selected_cols = list(selected.index)
        X_train_refined = X_train_scaled[selected_cols].copy()
        X_train_refined.insert(0, "const", 1.0)
        X_test_refined = X_test_scaled[selected_cols].copy()
        X_test_refined.insert(0, "const", 1.0)

        refined_model = sm.OLS(y_train, X_train_refined).fit()

        with open(model_dir / "daily_ols_refined_summary.txt", "w") as f:
            f.write(refined_model.summary().as_text())

        logger.info(
            f"Refined OLS R²: {refined_model.rsquared:.4f}, "
            f"Adj R²: {refined_model.rsquared_adj:.4f}"
        )

        # Save refined coefficients
        refined_coef_df = pd.DataFrame({
            "feature": refined_model.params.index,
            "coef": refined_model.params.values,
            "std_err": refined_model.bse.values,
            "t_stat": refined_model.tvalues.values,
            "p_value": refined_model.pvalues.values,
            "ci_lower": refined_model.conf_int()[0].values,
            "ci_upper": refined_model.conf_int()[1].values,
        })
        refined_coef_df["significant"] = refined_coef_df["p_value"] < 0.05
        refined_coef_df = refined_coef_df[refined_coef_df["feature"] != "const"]
        refined_coef_df.to_csv(model_dir / "daily_refined_coefficients.csv", index=False)

    logger.info(f"Daily regression models saved to {model_dir}")


def train_hourly_regression(city: str | None = None) -> None:
    """Train OLS + Lasso on hourly by-borough features (global model)."""
    city = city or CITY
    paths = city_paths(city)
    model_dir = paths["results_dir"] / "models" / "regression"
    model_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Training hourly by-borough regression models...")

    df = pl.read_parquet(paths["processed_dir"] / "features_hourly_geo.parquet")
    pdf = df.to_pandas()

    # One-hot encode borough (drop first for reference category)
    borough_dummies = pd.get_dummies(pdf["borough"], prefix="borough", drop_first=True)
    pdf = pd.concat([pdf, borough_dummies], axis=1)

    feature_cols = [
        c for c in pdf.columns
        if c not in NON_FEATURE_COLS
        and pdf[c].dtype in ["float64", "int64", "bool", "int32", "float32", "uint8"]
    ]
    target_col = "incident_count"

    logger.info(f"Features: {len(feature_cols)} columns (incl. borough dummies)")

    # Split
    splits = split_hourly(pdf, city=city)
    X_train = splits["train"][feature_cols].copy()
    y_train = splits["train"][target_col].copy()
    X_val = splits["val"][feature_cols].copy()
    y_val = splits["val"][target_col].copy()
    X_test = splits["test"][feature_cols].copy()
    y_test = splits["test"][target_col].copy()

    # Drop rows with NaN target, fill NaN features with training median
    train_mask = y_train.notna()
    X_train = X_train[train_mask]
    y_train = y_train[train_mask]
    train_medians = X_train.median()
    X_train = X_train.fillna(train_medians)

    val_mask = y_val.notna()
    X_val = X_val[val_mask].fillna(train_medians)
    y_val = y_val[val_mask]

    test_mask = y_test.notna()
    X_test_clean = X_test[test_mask].fillna(train_medians)
    y_test_clean = y_test[test_mask]

    logger.info(
        f"Training samples: {len(X_train):,} | "
        f"Validation: {len(X_val):,} | Test: {len(X_test_clean):,}"
    )

    # Standardize
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_clean), columns=feature_cols, index=X_test_clean.index
    )

    # ── OLS ──────────────────────────────────────────────────────
    logger.info("Fitting hourly OLS regression...")
    X_train_ols = X_train_scaled.copy()
    X_train_ols.insert(0, "const", 1.0)
    X_test_ols = X_test_scaled.copy()
    X_test_ols.insert(0, "const", 1.0)

    ols_model = sm.OLS(y_train, X_train_ols).fit()

    with open(model_dir / "hourly_ols_summary.txt", "w") as f:
        f.write(ols_model.summary().as_text())
    logger.info(f"Hourly OLS R²: {ols_model.rsquared:.4f}, Adj R²: {ols_model.rsquared_adj:.4f}")

    # Coefficients
    coef_df = pd.DataFrame({
        "feature": ols_model.params.index,
        "coef": ols_model.params.values,
        "std_err": ols_model.bse.values,
        "t_stat": ols_model.tvalues.values,
        "p_value": ols_model.pvalues.values,
        "ci_lower": ols_model.conf_int()[0].values,
        "ci_upper": ols_model.conf_int()[1].values,
    })
    coef_df["significant"] = coef_df["p_value"] < 0.05
    coef_df = coef_df[coef_df["feature"] != "const"]
    coef_df = coef_df.sort_values("p_value")
    coef_df.to_csv(model_dir / "hourly_coefficients.csv", index=False)

    # Predictions
    ols_pred = ols_model.predict(X_test_ols)
    pd.DataFrame({
        "hour": splits["test"][test_mask]["hour"].values,
        "borough": splits["test"][test_mask]["borough"].values,
        "y_true": y_test_clean.values,
        "y_pred": ols_pred.values,
    }).to_csv(model_dir / "hourly_test_predictions.csv", index=False)

    # ── Lasso ────────────────────────────────────────────────────
    logger.info("Fitting hourly Lasso with CV...")
    # Tune alpha on training data only with temporal CV
    tscv = TimeSeriesSplit(n_splits=5)
    lasso = LassoCV(cv=tscv, random_state=RANDOM_SEED, max_iter=10000)
    lasso.fit(X_train_scaled, y_train)
    logger.info(f"Hourly Lasso best alpha (from temporal CV on train): {lasso.alpha_:.6f}")

    # Refit on train+val with fixed alpha for final predictions
    X_lasso_scaled = pd.DataFrame(
        scaler.transform(pd.concat([X_train, X_val])[feature_cols]),
        columns=feature_cols,
    )
    y_lasso = pd.concat([y_train, y_val]).values
    lasso_final = Lasso(alpha=lasso.alpha_, max_iter=10000)
    lasso_final.fit(X_lasso_scaled, y_lasso)

    selected = pd.Series(lasso_final.coef_, index=feature_cols)
    selected = selected[selected != 0]
    logger.info(f"Hourly Lasso: {len(selected)}/{len(feature_cols)} features selected")

    lasso_pred = lasso_final.predict(X_test_scaled)
    pd.DataFrame({
        "hour": splits["test"][test_mask]["hour"].values,
        "borough": splits["test"][test_mask]["borough"].values,
        "y_true": y_test_clean.values,
        "y_pred": lasso_pred,
    }).to_csv(model_dir / "hourly_test_predictions_lasso.csv", index=False)

    # Save Lasso selected features
    lasso_coef_df = pd.DataFrame({
        "feature": selected.index,
        "coef": selected.values,
        "abs_coef": np.abs(selected.values),
    }).sort_values("abs_coef", ascending=False)
    lasso_coef_df.to_csv(model_dir / "hourly_lasso_coefficients.csv", index=False)

    with open(model_dir / "hourly_lasso_selected_features.json", "w") as f:
        json.dump(list(selected.index), f, indent=2)

    logger.info(f"Hourly regression models saved to {model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regression EMS Forecasting")
    parser.add_argument(
        "--granularity",
        choices=["daily", "hourly"],
        required=True,
    )
    parser.add_argument(
        "--city",
        type=str,
        default=None,
        help="City key (default: from CITY env var or settings)",
    )
    args = parser.parse_args()

    if args.granularity == "daily":
        train_daily_regression(city=args.city)
    else:
        train_hourly_regression(city=args.city)
