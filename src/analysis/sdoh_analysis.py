"""
Social Determinants of Health (SDoH) analysis of EMS demand.

Analyses:
1. Bivariate correlations: ACS variables vs. demand rates
2. Multivariable ecological regression: demand rate ~ SDoH
3. NYC health category differential SDoH associations
"""
import argparse
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from config.logging_config import setup_logging
from config.settings import CITY, CITY_CONFIGS, DATA_DIR, city_paths

logger = setup_logging("analysis.sdoh_analysis")

# ACS predictor variables for ecological regression.
# Reduced from 10 to 5 to address multicollinearity (VIF > 10) in
# small-N cities (SF ~27, Seattle ~30 ZCTAs). These 5 capture the
# core SDoH domains: economic (poverty), insurance access, demographics
# (age structure), housing (tenure), and racial composition.
SDOH_PREDICTORS = [
    "poverty_rate",
    "pct_65_plus",
    "pct_uninsured",
    "pct_renter",
    "pct_minority",
]

NYC_CALL_TYPES = ["sick", "injury", "edp", "diffbr", "drug", "card"]

HEALTH_CATEGORIES = {
    "sick": "General Medical",
    "injury": "Trauma",
    "edp": "Behavioral Health",
    "diffbr": "Respiratory",
    "drug": "Substance-Related",
    "card": "Cardiac",
}


def analyze_sdoh(city: str | None = None) -> None:
    """Run SDoH analysis for a given city."""
    city = city or CITY
    paths = city_paths(city)

    output_dir = paths["results_dir"] / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────
    merged_path = paths["processed_dir"] / "zcta_ems_acs.parquet"
    if not merged_path.exists():
        logger.error(f"Merged data not found at {merged_path}")
        return
    df = pd.read_parquet(merged_path)
    logger.info(f"[{city}] Loaded {len(df)} ZCTAs")

    # ── 1. Bivariate correlations ──────────────────────────────────
    logger.info(f"\n[{city}] === Bivariate Correlations ===")
    _bivariate_correlations(df, city, output_dir)

    # ── 2. Multivariable regression ────────────────────────────────
    logger.info(f"\n[{city}] === Multivariable Ecological Regression ===")
    _ecological_regression(df, city, output_dir, target="incidents_per_1000")

    # ── 3. NYC health category regressions ─────────────────────────
    if city == "nyc":
        logger.info(f"\n[{city}] === Health Category Differential Regressions ===")
        _health_category_regressions(df, output_dir)

    logger.info(f"\n[{city}] SDoH analysis complete. Results in {output_dir}")


def analyze_pooled() -> None:
    """Run pooled regression across all cities with city fixed effects."""
    output_dir = DATA_DIR.parent / "results" / "pooled" / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for city_key in CITY_CONFIGS:
        paths = city_paths(city_key)
        merged_path = paths["processed_dir"] / "zcta_ems_acs.parquet"
        if merged_path.exists():
            df = pd.read_parquet(merged_path)
            df["city"] = city_key
            frames.append(df)
            logger.info(f"Loaded {len(df)} ZCTAs for {city_key}")

    if len(frames) < 2:
        logger.warning("Need at least 2 cities for pooled analysis")
        return

    pooled = pd.concat(frames, ignore_index=True)
    logger.info(f"\nPooled dataset: {len(pooled)} ZCTAs across {len(frames)} cities")

    # Add city dummies (drop first for reference category), cast to float
    city_dummies = pd.get_dummies(pooled["city"], prefix="city", drop_first=True, dtype=float)
    pooled = pd.concat([pooled, city_dummies], axis=1)

    # Run regression with city fixed effects
    available = [p for p in SDOH_PREDICTORS if p in pooled.columns]
    dummy_cols = [c for c in city_dummies.columns]
    predictors = available + dummy_cols

    _ecological_regression(
        pooled, "pooled", output_dir,
        target="incidents_per_1000",
        extra_predictors=dummy_cols,
    )


def _bivariate_correlations(df: pd.DataFrame, city: str, output_dir) -> None:
    """Compute Pearson and Spearman correlations between ACS vars and demand."""
    target = "incidents_per_1000"
    available = [p for p in SDOH_PREDICTORS if p in df.columns]

    results = []
    for var in available:
        valid = df[[target, var]].dropna()
        if len(valid) < 5:
            continue

        r_pearson, p_pearson = stats.pearsonr(valid[target], valid[var])
        r_spearman, p_spearman = stats.spearmanr(valid[target], valid[var])

        results.append({
            "city": city,
            "variable": var,
            "n": len(valid),
            "pearson_r": round(float(r_pearson), 4),
            "pearson_p": float(p_pearson),
            "spearman_rho": round(float(r_spearman), 4),
            "spearman_p": float(p_spearman),
            "significant_005": p_spearman < 0.05,
        })

        sig = "*" if p_spearman < 0.05 else " "
        logger.info(
            f"  {var:30s}: Spearman rho={r_spearman:+.3f} (p={p_spearman:.3f}){sig} "
            f"| Pearson r={r_pearson:+.3f}"
        )

    corr_df = pd.DataFrame(results)
    corr_df.to_csv(output_dir / "sdoh_correlations.csv", index=False)

    # Also save the full correlation matrix of all SDoH predictors
    sdoh_data = df[available].dropna()
    if len(sdoh_data) > 5:
        full_corr = sdoh_data.corr(method="spearman")
        full_corr.to_csv(output_dir / "sdoh_predictor_correlations.csv")


def _ecological_regression(
    df: pd.DataFrame,
    city: str,
    output_dir,
    target: str = "incidents_per_1000",
    extra_predictors: list[str] | None = None,
) -> None:
    """Fit OLS ecological regression: demand rate ~ SDoH variables."""
    available = [p for p in SDOH_PREDICTORS if p in df.columns]
    if extra_predictors:
        available = available + extra_predictors

    # Drop rows with NaN in target or any predictor
    cols_needed = [target] + available
    clean = df[cols_needed].dropna()

    if len(clean) < len(available) + 5:
        logger.warning(
            f"[{city}] Only {len(clean)} complete cases for {len(available)} predictors — "
            f"insufficient for regression"
        )
        return

    logger.info(f"[{city}] Regression with {len(clean)} ZCTAs, {len(available)} predictors")

    y = clean[target]
    X = clean[available]

    # Standardize predictors (for coefficient comparability)
    sdoh_cols = [p for p in SDOH_PREDICTORS if p in available]
    scaler = StandardScaler()
    X_scaled = X.copy()
    X_scaled[sdoh_cols] = scaler.fit_transform(X[sdoh_cols])

    # Add constant
    X_ols = sm.add_constant(X_scaled)

    # Fit OLS with robust standard errors (HC1)
    model = sm.OLS(y, X_ols).fit(cov_type="HC1")

    # Save full summary
    summary_path = output_dir / f"sdoh_regression_summary_{city}.txt"
    with open(summary_path, "w") as f:
        f.write(str(model.summary()))
    logger.info(f"Regression summary saved to {summary_path}")

    # Extract coefficients
    coef_df = pd.DataFrame({
        "variable": model.params.index,
        "coefficient": model.params.values,
        "std_error": model.bse.values,
        "t_stat": model.tvalues.values,
        "p_value": model.pvalues.values,
        "ci_lower": model.conf_int()[0].values,
        "ci_upper": model.conf_int()[1].values,
        "significant": model.pvalues.values < 0.05,
    })
    coef_df.to_csv(output_dir / f"sdoh_regression_coefficients_{city}.csv", index=False)

    # Key metrics
    metrics = {
        "city": city,
        "n_observations": int(model.nobs),
        "n_predictors": len(available),
        "r_squared": round(float(model.rsquared), 4),
        "adj_r_squared": round(float(model.rsquared_adj), 4),
        "f_statistic": round(float(model.fvalue), 2),
        "f_p_value": float(model.f_pvalue),
        "aic": round(float(model.aic), 2),
        "bic": round(float(model.bic), 2),
    }
    with open(output_dir / f"sdoh_regression_metrics_{city}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"R² = {model.rsquared:.4f}, Adj R² = {model.rsquared_adj:.4f}")
    logger.info(f"F = {model.fvalue:.2f} (p = {model.f_pvalue:.2e})")

    # Log significant coefficients
    sig = coef_df[coef_df["significant"] & (coef_df["variable"] != "const")]
    if len(sig) > 0:
        logger.info(f"\nSignificant predictors (p < 0.05):")
        for _, row in sig.iterrows():
            logger.info(
                f"  {row['variable']:30s}: beta={row['coefficient']:+.3f} "
                f"(SE={row['std_error']:.3f}, p={row['p_value']:.4f})"
            )

    # VIF analysis (only for SDoH predictors, not dummies)
    if len(sdoh_cols) > 1:
        X_vif = X_scaled[sdoh_cols].copy()
        X_vif = sm.add_constant(X_vif)
        vif_data = pd.DataFrame({
            "variable": sdoh_cols,
            "VIF": [
                variance_inflation_factor(X_vif.values, i + 1)
                for i in range(len(sdoh_cols))
            ],
        }).sort_values("VIF", ascending=False)
        vif_data.to_csv(output_dir / f"sdoh_vif_{city}.csv", index=False)

        high_vif = vif_data[vif_data["VIF"] > 10]
        if len(high_vif) > 0:
            logger.warning(f"High VIF (>10) variables:")
            for _, row in high_vif.iterrows():
                logger.warning(f"  {row['variable']}: VIF={row['VIF']:.1f}")


def _health_category_regressions(df: pd.DataFrame, output_dir) -> None:
    """NYC-only: separate regressions for each health category.

    Tests whether different SDoH factors drive different types of
    EMS demand (e.g., poverty predicts behavioral health more than cardiac).
    """
    available = [p for p in SDOH_PREDICTORS if p in df.columns]

    all_results = []

    for ct in NYC_CALL_TYPES:
        target = f"{ct}_per_1000"
        if target not in df.columns:
            continue

        label = HEALTH_CATEGORIES.get(ct, ct)
        clean = df[[target] + available].dropna()

        if len(clean) < len(available) + 5:
            logger.warning(f"Insufficient data for {label} regression")
            continue

        y = clean[target]
        X = clean[available]

        scaler = StandardScaler()
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X), columns=available, index=X.index
        )
        X_ols = sm.add_constant(X_scaled)

        model = sm.OLS(y, X_ols).fit(cov_type="HC1")

        logger.info(f"\n{label} ({ct}): R²={model.rsquared:.4f}, N={int(model.nobs)}")

        # Collect coefficients for comparison
        for var in available:
            if var in model.params.index:
                all_results.append({
                    "category": label,
                    "category_code": ct,
                    "variable": var,
                    "coefficient": round(float(model.params[var]), 4),
                    "std_error": round(float(model.bse[var]), 4),
                    "p_value": float(model.pvalues[var]),
                    "significant": model.pvalues[var] < 0.05,
                    "r_squared": round(float(model.rsquared), 4),
                })

        # Save individual model summary
        with open(output_dir / f"sdoh_regression_{ct}.txt", "w") as f:
            f.write(str(model.summary()))

    # Save comparative results
    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(output_dir / "health_category_sdoh_comparison.csv", index=False)

        # Pivot for easy comparison: rows=SDoH variables, cols=categories
        pivot = results_df.pivot_table(
            index="variable",
            columns="category",
            values="coefficient",
        )
        pivot.to_csv(output_dir / "health_category_coefficient_comparison.csv")

        logger.info(f"\nCoefficient comparison across health categories:")
        logger.info(f"\n{pivot.round(3).to_string()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SDoH analysis of EMS demand")
    parser.add_argument("--city", default=CITY, choices=list(CITY_CONFIGS))
    parser.add_argument("--pooled", action="store_true", help="Run pooled multi-city regression")
    args = parser.parse_args()

    if args.pooled:
        analyze_pooled()
    else:
        analyze_sdoh(args.city)
