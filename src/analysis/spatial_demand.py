"""
Spatial demand analysis for EMS incidents at the ZCTA level.

Analyses:
1. Demand rate mapping (incidents per 1,000 population by ZCTA)
2. Temporal stability of spatial demand patterns
3. NYC health category decomposition by ZCTA
"""
import argparse
import json

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from config.logging_config import setup_logging
from config.settings import CITY, CITY_CONFIGS, get_city_config, city_paths

logger = setup_logging("analysis.spatial_demand")

NYC_CALL_TYPES = ["sick", "injury", "edp", "diffbr", "drug", "card"]

HEALTH_CATEGORIES = {
    "sick": "General Medical",
    "injury": "Trauma",
    "edp": "Behavioral Health",
    "diffbr": "Respiratory",
    "drug": "Substance-Related",
    "card": "Cardiac",
}


def analyze_spatial_demand(city: str | None = None) -> None:
    """Run spatial demand analyses for a given city."""
    city = city or CITY
    paths = city_paths(city)
    cfg = get_city_config(city)

    output_dir = paths["results_dir"] / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load merged ZCTA-EMS-ACS data ──────────────────────────────
    merged_path = paths["processed_dir"] / "zcta_ems_acs.parquet"
    if not merged_path.exists():
        logger.error(f"Merged data not found at {merged_path}. Run merge_acs_ems first.")
        return
    df = pd.read_parquet(merged_path)
    logger.info(f"[{city}] Loaded {len(df)} ZCTAs from {merged_path}")

    # ── 1. Demand rate summary ─────────────────────────────────────
    logger.info(f"\n[{city}] === Demand Rate Analysis ===")

    demand_summary = df[["zipcode", "total_population", "annual_incidents",
                         "incidents_per_1000"]].copy()
    demand_summary = demand_summary.sort_values("incidents_per_1000", ascending=False)
    demand_summary.to_csv(output_dir / "zcta_demand_rates.csv", index=False)

    logger.info(f"Median demand rate: {df['incidents_per_1000'].median():.1f} per 1,000")
    logger.info(f"IQR: {df['incidents_per_1000'].quantile(0.25):.1f} - {df['incidents_per_1000'].quantile(0.75):.1f}")
    logger.info(f"Range: {df['incidents_per_1000'].min():.1f} - {df['incidents_per_1000'].max():.1f}")
    logger.info(f"Coefficient of variation: {df['incidents_per_1000'].std()/df['incidents_per_1000'].mean():.2f}")

    # Gini coefficient of demand rates
    rates = np.sort(df["incidents_per_1000"].dropna().values)
    n = len(rates)
    if n > 0:
        gini = (2 * np.sum((np.arange(1, n + 1)) * rates) - (n + 1) * np.sum(rates)) / (n * np.sum(rates))
        logger.info(f"Gini coefficient of demand rates: {gini:.3f}")

    # ── 2. Temporal stability of spatial patterns ──────────────────
    logger.info(f"\n[{city}] === Temporal Stability Analysis ===")
    _analyze_temporal_stability(city, paths, output_dir)

    # ── 3. NYC health category decomposition ───────────────────────
    if city == "nyc":
        logger.info(f"\n[{city}] === Health Category Decomposition ===")
        _analyze_health_categories(df, output_dir)

    logger.info(f"\n[{city}] Spatial demand analysis complete. Results in {output_dir}")


def _analyze_temporal_stability(city: str, paths: dict, output_dir) -> None:
    """Test whether spatial demand patterns are structurally persistent.

    Computes Spearman rank correlation of ZCTA demand rates between
    an early period and a late period.
    """
    zip_path = paths["processed_dir"] / "ts_daily_zipcode.parquet"
    if not zip_path.exists():
        logger.warning("Daily zipcode data not found — skipping temporal stability")
        return

    ems = pl.read_parquet(zip_path)

    # Define early and late periods
    early_start = "2010-01-01"
    early_end = "2015-12-31"
    late_start = "2020-01-01"
    late_end = "2024-12-31"

    # For cities with later data start, adjust
    cfg = get_city_config(city)
    data_start = cfg["data_start"]
    if data_start > early_start:
        early_start = data_start
        early_end_dt = pd.Timestamp(early_start) + pd.DateOffset(years=3)
        early_end = early_end_dt.strftime("%Y-%m-%d")

    early = (
        ems.filter(
            (pl.col("date") >= pl.lit(early_start).str.to_date())
            & (pl.col("date") <= pl.lit(early_end).str.to_date())
        )
        .group_by("zipcode")
        .agg(pl.col("incident_count").mean().alias("early_avg"))
    )

    late = (
        ems.filter(
            (pl.col("date") >= pl.lit(late_start).str.to_date())
            & (pl.col("date") <= pl.lit(late_end).str.to_date())
        )
        .group_by("zipcode")
        .agg(pl.col("incident_count").mean().alias("late_avg"))
    )

    merged = early.join(late, on="zipcode", how="inner").to_pandas()

    if len(merged) < 5:
        logger.warning(f"Only {len(merged)} ZCTAs with data in both periods — skipping")
        return

    # Spearman rank correlation
    rho, p_value = stats.spearmanr(merged["early_avg"], merged["late_avg"])

    # Pearson correlation
    r, r_p = stats.pearsonr(merged["early_avg"], merged["late_avg"])

    result = {
        "city": city,
        "early_period": f"{early_start} to {early_end}",
        "late_period": f"{late_start} to {late_end}",
        "n_zctas": len(merged),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(p_value),
        "pearson_r": round(float(r), 4),
        "pearson_p": float(r_p),
    }

    with open(output_dir / "temporal_stability.json", "w") as f:
        json.dump(result, f, indent=2)

    merged.to_csv(output_dir / "temporal_stability_data.csv", index=False)

    logger.info(f"Spearman rho = {rho:.4f} (p = {p_value:.2e})")
    logger.info(f"Pearson r = {r:.4f} (p = {r_p:.2e})")
    logger.info(f"N ZCTAs: {len(merged)}")


def _analyze_health_categories(df: pd.DataFrame, output_dir) -> None:
    """NYC-only: analyze per-ZCTA rates for each health category."""
    cat_cols = [f"{ct}_per_1000" for ct in NYC_CALL_TYPES if f"{ct}_per_1000" in df.columns]

    if not cat_cols:
        logger.warning("No health category per-capita columns found")
        return

    # Summary statistics
    cat_summary = df[["zipcode"] + cat_cols].copy()
    cat_summary.to_csv(output_dir / "health_category_rates.csv", index=False)

    logger.info("Per-capita rates by health category (per 1,000):")
    for col in cat_cols:
        ct = col.replace("_per_1000", "")
        label = HEALTH_CATEGORIES.get(ct, ct)
        values = df[col].dropna()
        logger.info(
            f"  {label:20s}: median={values.median():.2f}, "
            f"mean={values.mean():.2f}, std={values.std():.2f}, "
            f"range=[{values.min():.2f}, {values.max():.2f}]"
        )

    # Correlation matrix between health categories
    cat_data = df[cat_cols].dropna()
    if len(cat_data) > 5:
        corr_matrix = cat_data.corr(method="spearman")
        corr_matrix.to_csv(output_dir / "health_category_correlations.csv")
        logger.info(f"\nHealth category correlation matrix (Spearman):")
        logger.info(f"\n{corr_matrix.round(3).to_string()}")

    # Which categories have the highest spatial inequality?
    cv_results = {}
    for col in cat_cols:
        ct = col.replace("_per_1000", "")
        values = df[col].dropna()
        if values.mean() > 0:
            cv_results[HEALTH_CATEGORIES.get(ct, ct)] = round(float(values.std() / values.mean()), 3)

    logger.info(f"\nCoefficient of variation by category:")
    for cat, cv in sorted(cv_results.items(), key=lambda x: x[1], reverse=True):
        logger.info(f"  {cat:20s}: {cv:.3f}")

    with open(output_dir / "health_category_cv.json", "w") as f:
        json.dump(cv_results, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spatial demand analysis by ZCTA")
    parser.add_argument("--city", default=CITY, choices=list(CITY_CONFIGS))
    args = parser.parse_args()
    analyze_spatial_demand(args.city)
