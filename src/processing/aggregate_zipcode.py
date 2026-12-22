"""
Aggregate cleaned EMS data into daily time series by zip code (ZCTA).

For NYC and SF, groups by the native 'zipcode' column.
For Seattle, performs spatial join of lat/lon to Census ZCTA boundaries.

Output: ts_daily_zipcode.parquet — incident counts per day per zip code
"""
import argparse
import datetime as dt
import re
from pathlib import Path

import polars as pl

from config.logging_config import setup_logging
from config.settings import CITY, CITY_CONFIGS, ZCTA_PATTERNS, get_city_config, city_paths

logger = setup_logging("processing.aggregate_zipcode")

# NYC-specific call types for health category decomposition
NYC_CALL_TYPES = ["SICK", "INJURY", "EDP", "DIFFBR", "DRUG", "CARD"]

# Minimum total incidents per zip code to include (noise filter)
MIN_INCIDENTS_PER_ZIP = 100


def _get_seattle_zipcodes(df: pl.DataFrame, city: str) -> pl.DataFrame:
    """Spatial join Seattle lat/lon to Census ZCTA boundaries.

    Downloads the ZCTA shapefile on first call and caches it locally.
    Returns the input DataFrame with a 'zipcode' column added.
    """
    import geopandas as gpd
    from shapely.geometry import Point

    logger.info("[seattle] Performing spatial join of lat/lon to ZCTA boundaries...")

    paths = city_paths(city)
    cache_dir = paths["raw_dir"] / "census"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Download or load cached ZCTA shapefile
    zcta_cache = cache_dir / "tl_2020_us_zcta520.zip"
    zcta_url = "https://www2.census.gov/geo/tiger/TIGER2020/ZCTA520/tl_2020_us_zcta520.zip"

    if zcta_cache.exists():
        logger.info(f"[seattle] Loading cached ZCTA shapefile from {zcta_cache}")
        zcta = gpd.read_file(f"zip://{zcta_cache}")
    else:
        logger.info(f"[seattle] Downloading ZCTA shapefile (~500MB)...")
        zcta = gpd.read_file(zcta_url)
        # Cache for next time
        import urllib.request
        urllib.request.urlretrieve(zcta_url, zcta_cache)
        logger.info(f"[seattle] Cached shapefile to {zcta_cache}")

    # Filter to Seattle-area ZCTAs (981xx)
    pattern = ZCTA_PATTERNS["seattle"]
    sea_mask = zcta["ZCTA5CE20"].str.match(pattern)
    zcta_sea = zcta[sea_mask].copy()
    logger.info(f"[seattle] Filtered to {len(zcta_sea)} Seattle-area ZCTAs")

    # Convert Polars to pandas for geopandas operations
    pdf = df.select(["incident_datetime", "latitude", "longitude", "is_life_threatening"]).to_pandas()
    pdf = pdf.dropna(subset=["latitude", "longitude"])

    # Build point geometries
    geometry = [Point(xy) for xy in zip(pdf["longitude"], pdf["latitude"])]
    points = gpd.GeoDataFrame(pdf, geometry=geometry, crs="EPSG:4326")

    # Spatial join
    joined = gpd.sjoin(
        points,
        zcta_sea[["ZCTA5CE20", "geometry"]],
        how="inner",
        predicate="within",
    )
    joined = joined.rename(columns={"ZCTA5CE20": "zipcode"})

    logger.info(
        f"[seattle] Spatial join: {len(pdf):,} points → {len(joined):,} matched "
        f"({len(joined)/len(pdf)*100:.1f}% coverage)"
    )

    # Convert back to Polars
    result = pl.from_pandas(
        joined[["incident_datetime", "zipcode", "is_life_threatening"]].reset_index(drop=True)
    )
    return result


def aggregate_daily_zipcode(city: str | None = None) -> None:
    """Aggregate EMS incidents into daily time series by zip code."""
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    processed_dir = paths["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "ts_daily_zipcode.parquet"

    logger.info(f"[{city}] Loading cleaned EMS data for zip-code aggregation...")
    df = pl.read_parquet(paths["ems_cleaned_parquet"])
    logger.info(f"[{city}] Loaded {df.height:,} rows")

    has_call_type = "initial_call_type" in df.columns and city == "nyc"
    zcta_pattern = ZCTA_PATTERNS.get(city)

    # ── Get zipcode column ─────────────────────────────────────────
    if city == "seattle":
        # Seattle: spatial join to get zip codes
        df_with_zip = _get_seattle_zipcodes(df, city)
    elif "zipcode" in df.columns:
        # NYC, SF: native zipcode column
        df_with_zip = df.filter(
            pl.col("zipcode").is_not_null() & (pl.col("zipcode") != "")
        )
        null_count = df.height - df_with_zip.height
        logger.info(f"[{city}] Dropped {null_count:,} rows with null/empty zipcode ({null_count/df.height*100:.1f}%)")
    else:
        logger.error(f"[{city}] No zipcode column and not Seattle — cannot aggregate by zip")
        return

    # Validate zip codes match expected ZCTA pattern
    if zcta_pattern:
        before = df_with_zip.height
        df_with_zip = df_with_zip.filter(
            pl.col("zipcode").str.contains(zcta_pattern)
        )
        filtered = before - df_with_zip.height
        if filtered > 0:
            logger.info(f"[{city}] Filtered {filtered:,} rows with non-matching zip codes")

    # ── Filter to high-volume zip codes ────────────────────────────
    zip_counts = df_with_zip.group_by("zipcode").agg(pl.len().alias("_n"))
    valid_zips = zip_counts.filter(pl.col("_n") >= MIN_INCIDENTS_PER_ZIP)["zipcode"].to_list()
    df_with_zip = df_with_zip.filter(pl.col("zipcode").is_in(valid_zips))

    logger.info(f"[{city}] Valid zip codes (>={MIN_INCIDENTS_PER_ZIP} incidents): {len(valid_zips)}")

    # ── Build aggregation expressions ──────────────────────────────
    agg_exprs = [
        pl.len().alias("incident_count"),
        pl.col("is_life_threatening").sum().alias("life_threatening_count"),
    ]

    # NYC-specific: call type breakdown for health categories
    if has_call_type:
        for ct in NYC_CALL_TYPES:
            agg_exprs.append(
                (pl.col("initial_call_type") == ct)
                .sum()
                .alias(f"calltype_{ct.lower()}_count")
            )

    # ── Aggregate by date and zipcode ──────────────────────────────
    daily = (
        df_with_zip.with_columns(
            pl.col("incident_datetime").dt.date().alias("date")
        )
        .group_by(["date", "zipcode"])
        .agg(agg_exprs)
        .sort(["date", "zipcode"])
    )

    # ── Scaffold all date x zip combinations ───────────────────────
    data_start = cfg["data_start"]
    data_end = cfg["data_end"]
    date_range = pl.date_range(
        dt.date.fromisoformat(data_start),
        dt.date.fromisoformat(data_end),
        interval="1d",
        eager=True,
    )
    zip_series = pl.Series("zipcode", sorted(valid_zips))

    scaffold = pl.DataFrame({"date": date_range}).join(
        pl.DataFrame({"zipcode": zip_series}), how="cross"
    )

    daily = scaffold.join(
        daily, on=["date", "zipcode"], how="left"
    ).with_columns(
        pl.col("incident_count").fill_null(0),
        pl.col("life_threatening_count").fill_null(0),
    )

    # Fill call type columns with 0 if they exist
    if has_call_type:
        for ct in NYC_CALL_TYPES:
            col_name = f"calltype_{ct.lower()}_count"
            if col_name in daily.columns:
                daily = daily.with_columns(pl.col(col_name).fill_null(0))

    # ── Write output ───────────────────────────────────────────────
    daily.write_parquet(output_path)
    logger.info(f"[{city}] Daily by zipcode: {daily.height:,} rows → {output_path}")
    logger.info(f"Date range: {daily['date'].min()} to {daily['date'].max()}")
    logger.info(f"Zip codes: {daily['zipcode'].n_unique()}")
    logger.info(
        f"Avg daily incidents (per zip): "
        f"{daily['incident_count'].mean():.1f}"
    )

    # ── Summary statistics ─────────────────────────────────────────
    annual = (
        daily.group_by("zipcode")
        .agg(pl.col("incident_count").sum().alias("total_incidents"))
        .sort("total_incidents", descending=True)
    )
    logger.info(f"\nTop 10 zip codes by total incidents:")
    logger.info(f"\n{annual.head(10)}")

    total_in_zips = annual["total_incidents"].sum()
    logger.info(f"\nTotal incidents in zip-code data: {total_in_zips:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Aggregate EMS data into daily time series by zip code"
    )
    parser.add_argument(
        "--city",
        default=CITY,
        choices=list(CITY_CONFIGS),
        help="City to aggregate data for",
    )
    args = parser.parse_args()
    aggregate_daily_zipcode(args.city)
