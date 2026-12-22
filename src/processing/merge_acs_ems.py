"""
Merge zip-code level EMS demand aggregates with ACS census variables.

Computes derived variables including per-capita incident rates and
demographic compositions. Output is the primary dataset for SDoH analysis.
"""
import argparse

import numpy as np
import pandas as pd
import polars as pl

from config.logging_config import setup_logging
from config.settings import CITY, CITY_CONFIGS, DATA_DIR, get_city_config, city_paths

logger = setup_logging("processing.merge_acs_ems")

# NYC call types for health category per-capita rates
NYC_CALL_TYPES = ["sick", "injury", "edp", "diffbr", "drug", "card"]

# Human-readable health category labels
HEALTH_CATEGORIES = {
    "sick": "General Medical",
    "injury": "Trauma",
    "edp": "Behavioral Health",
    "diffbr": "Respiratory",
    "drug": "Substance-Related",
    "card": "Cardiac",
}


def merge_acs_ems(city: str | None = None) -> None:
    """Merge ACS census data with zip-level EMS demand."""
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    processed_dir = paths["processed_dir"]

    acs_path = DATA_DIR / "raw" / "census" / "acs_zcta_2022.parquet"
    ems_path = processed_dir / "ts_daily_zipcode.parquet"
    output_path = processed_dir / "zcta_ems_acs.parquet"

    # ── Load ACS data ──────────────────────────────────────────────
    if not acs_path.exists():
        logger.error(f"ACS data not found at {acs_path}. Run download_acs first.")
        return
    acs = pd.read_parquet(acs_path)
    acs_city = acs[acs["city"] == city].copy()
    logger.info(f"[{city}] ACS data: {len(acs_city)} ZCTAs")

    if len(acs_city) == 0:
        logger.error(f"[{city}] No ACS data found for city '{city}'")
        return

    # ── Load EMS zip-code data ─────────────────────────────────────
    if not ems_path.exists():
        logger.error(f"EMS zip data not found at {ems_path}. Run aggregate_zipcode first.")
        return
    ems = pl.read_parquet(ems_path)
    logger.info(f"[{city}] EMS zip data: {ems.height:,} rows, {ems['zipcode'].n_unique()} zips")

    # ── Compute annual aggregates per zip code ─────────────────────
    # Use the most recent complete year of data for per-capita rates
    # This avoids edge effects from partial years
    agg_exprs = [
        pl.col("incident_count").sum().alias("total_incidents"),
        pl.col("incident_count").mean().alias("avg_daily_incidents"),
        pl.col("life_threatening_count").sum().alias("total_life_threatening"),
    ]

    # NYC health categories
    if city == "nyc":
        for ct in NYC_CALL_TYPES:
            col = f"calltype_{ct}_count"
            if col in ems.columns:
                agg_exprs.append(
                    pl.col(col).sum().alias(f"total_{ct}")
                )

    ems_annual = (
        ems.group_by("zipcode")
        .agg(agg_exprs)
    ).to_pandas()

    # Compute years of data for annualization
    date_range = ems.select(
        (pl.col("date").max() - pl.col("date").min()).dt.total_days()
    ).item()
    years = max(date_range / 365.25, 1.0)
    logger.info(f"[{city}] Data spans {years:.1f} years")

    # Annualize counts
    ems_annual["annual_incidents"] = ems_annual["total_incidents"] / years
    ems_annual["annual_life_threatening"] = ems_annual["total_life_threatening"] / years

    if city == "nyc":
        for ct in NYC_CALL_TYPES:
            total_col = f"total_{ct}"
            if total_col in ems_annual.columns:
                ems_annual[f"annual_{ct}"] = ems_annual[total_col] / years

    # ── Merge ACS + EMS ────────────────────────────────────────────
    merged = ems_annual.merge(
        acs_city,
        left_on="zipcode",
        right_on="zcta",
        how="inner",
    )
    logger.info(f"[{city}] Merged: {len(merged)} ZCTAs (inner join)")

    unmatched_ems = set(ems_annual["zipcode"]) - set(acs_city["zcta"])
    unmatched_acs = set(acs_city["zcta"]) - set(ems_annual["zipcode"])
    if unmatched_ems:
        logger.info(f"[{city}] EMS zips not in ACS: {len(unmatched_ems)}")
    if unmatched_acs:
        logger.info(f"[{city}] ACS ZCTAs not in EMS: {len(unmatched_acs)}")

    # ── Compute derived variables ──────────────────────────────────
    pop = merged["total_population"]

    # Per-capita rates (per 1,000 population)
    merged["incidents_per_1000"] = np.where(
        pop > 0, (merged["annual_incidents"] / pop) * 1000, np.nan
    )
    merged["life_threatening_per_1000"] = np.where(
        pop > 0, (merged["annual_life_threatening"] / pop) * 1000, np.nan
    )

    # NYC health category per-capita rates
    if city == "nyc":
        for ct in NYC_CALL_TYPES:
            annual_col = f"annual_{ct}"
            if annual_col in merged.columns:
                merged[f"{ct}_per_1000"] = np.where(
                    pop > 0, (merged[annual_col] / pop) * 1000, np.nan
                )

    # Demographic compositions
    if "tenure_total" in merged.columns and "renter_occupied" in merged.columns:
        merged["pct_renter"] = np.where(
            merged["tenure_total"] > 0,
            merged["renter_occupied"] / merged["tenure_total"] * 100,
            np.nan,
        )

    if "race_total" in merged.columns and "white_nh" in merged.columns:
        merged["pct_minority"] = np.where(
            merged["race_total"] > 0,
            (1 - merged["white_nh"] / merged["race_total"]) * 100,
            np.nan,
        )

    if "race_total" in merged.columns and "black_nh" in merged.columns:
        merged["pct_black"] = np.where(
            merged["race_total"] > 0,
            merged["black_nh"] / merged["race_total"] * 100,
            np.nan,
        )

    if "race_total" in merged.columns and "hispanic" in merged.columns:
        merged["pct_hispanic"] = np.where(
            merged["race_total"] > 0,
            merged["hispanic"] / merged["race_total"] * 100,
            np.nan,
        )

    # Population density (people per sq km — approximate using housing units as proxy)
    # Note: actual area calculation requires ZCTA geometry, done in spatial_demand.py

    # ── Drop rows with zero population ─────────────────────────────
    zero_pop = merged["total_population"] <= 0
    if zero_pop.any():
        logger.info(f"[{city}] Dropping {zero_pop.sum()} ZCTAs with zero population")
        merged = merged[~zero_pop].copy()

    # ── Save ───────────────────────────────────────────────────────
    merged.to_parquet(output_path, index=False)
    logger.info(f"[{city}] Merged ZCTA-EMS-ACS data: {len(merged)} rows → {output_path}")

    # ── Summary statistics ─────────────────────────────────────────
    logger.info(f"\n[{city}] Summary of key variables:")
    summary_cols = [
        "incidents_per_1000", "total_population", "median_household_income",
        "poverty_rate", "pct_65_plus", "pct_uninsured", "median_age",
    ]
    available = [c for c in summary_cols if c in merged.columns]
    logger.info(f"\n{merged[available].describe().round(2).to_string()}")

    if city == "nyc":
        logger.info(f"\n[{city}] Health category rates (per 1,000):")
        cat_cols = [f"{ct}_per_1000" for ct in NYC_CALL_TYPES if f"{ct}_per_1000" in merged.columns]
        if cat_cols:
            logger.info(f"\n{merged[cat_cols].describe().round(2).to_string()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge ACS census data with zip-level EMS demand"
    )
    parser.add_argument(
        "--city",
        default=CITY,
        choices=list(CITY_CONFIGS),
        help="City to merge data for",
    )
    args = parser.parse_args()
    merge_acs_ems(args.city)
