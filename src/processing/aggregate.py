"""
Aggregate cleaned EMS data into time series for any configured city.

Outputs:
1. ts_daily_citywide.parquet — incident counts per day, citywide
2. ts_hourly_geo.parquet — incident counts per hour per geography unit
"""
import argparse
import datetime as dt

import polars as pl

from config.logging_config import setup_logging
from config.settings import CITY, CITY_CONFIGS, get_city_config, city_paths

logger = setup_logging("processing.aggregate")

# NYC-specific call types for breakdown columns (only available for NYC)
NYC_CALL_TYPES = ["SICK", "INJURY", "EDP", "DIFFBR", "DRUG", "CARD"]


def aggregate_daily_citywide(city: str | None = None) -> None:
    """Aggregate EMS incidents into daily citywide time series."""
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    processed_dir = paths["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "ts_daily_citywide.parquet"

    logger.info(f"[{city}] Loading cleaned EMS data...")
    df = pl.read_parquet(paths["ems_cleaned_parquet"])
    logger.info(f"[{city}] Loaded {df.height:,} rows")

    # Determine which columns are available (schema differs by city)
    has_severity = "initial_severity_level_code" in df.columns
    has_call_type = "initial_call_type" in df.columns
    has_held = "is_held" in df.columns
    has_special_event = "is_special_event" in df.columns
    geo_col = cfg["geography_col"]
    region_col = cfg.get("geography_region_col")

    # Build aggregation expressions
    agg_exprs = [
        pl.len().alias("incident_count"),
        # Response times (only valid ones)
        pl.col("dispatch_response_seconds")
        .filter(pl.col("valid_dispatch_time"))
        .mean()
        .alias("avg_dispatch_seconds"),
        pl.col("incident_response_seconds")
        .filter(pl.col("valid_incident_time"))
        .mean()
        .alias("avg_response_seconds"),
        # Life-threatening breakdown
        pl.col("is_life_threatening").sum().alias("life_threatening_count"),
    ]

    # NYC-specific: region (borough) breakdown
    if region_col and region_col in df.columns and cfg.get("regions"):
        for region in cfg["regions"]:
            key = region.lower().replace(" / ", "_").replace(" ", "_")
            agg_exprs.append(
                (pl.col(region_col) == region).sum().alias(f"count_{key}")
            )

    # NYC-specific: severity breakdown (1-9)
    if has_severity:
        for s in range(1, 10):
            agg_exprs.append(
                (pl.col("initial_severity_level_code") == str(s))
                .sum()
                .alias(f"severity_{s}_count")
            )

    # NYC-specific: call type counts
    if has_call_type and city == "nyc":
        for ct in NYC_CALL_TYPES:
            agg_exprs.append(
                (pl.col("initial_call_type") == ct)
                .sum()
                .alias(f"calltype_{ct.lower()}_count")
            )

    # Indicator counts
    if has_held:
        agg_exprs.append(pl.col("is_held").sum().alias("held_count"))
    if has_special_event:
        agg_exprs.append(pl.col("is_special_event").sum().alias("special_event_count"))

    # Aggregate by date
    daily = (
        df.with_columns(pl.col("incident_datetime").dt.date().alias("date"))
        .group_by("date")
        .agg(agg_exprs)
        .sort("date")
    )

    # Fill in any missing dates with zeros
    data_start = cfg["data_start"]
    data_end = cfg["data_end"]
    date_range = pl.date_range(
        dt.date.fromisoformat(data_start),
        dt.date.fromisoformat(data_end),
        interval="1d",
        eager=True,
    )
    date_df = pl.DataFrame({"date": date_range})

    daily = date_df.join(daily, on="date", how="left").with_columns(
        pl.col("incident_count").fill_null(0)
    )

    daily.write_parquet(output_path)
    logger.info(f"[{city}] Daily citywide: {daily.height:,} rows → {output_path}")
    logger.info(f"Date range: {daily['date'].min()} to {daily['date'].max()}")
    logger.info(f"Avg daily incidents: {daily['incident_count'].mean():.0f}")


def aggregate_hourly_geo(city: str | None = None) -> None:
    """Aggregate EMS incidents into hourly per-geography time series.

    Uses the city's geography_col (dispatch_area for NYC, station_area for SF,
    first_in_district for LA) as the spatial unit. The region column (borough
    for NYC, battalion for SF) is carried through as a categorical feature.
    """
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    processed_dir = paths["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "ts_hourly_geo.parquet"

    geo_col = cfg["geography_col"]
    region_col = cfg.get("geography_region_col")
    hourly_start = cfg["hourly_start"]
    data_end = cfg["data_end"]

    logger.info(f"[{city}] Loading cleaned EMS data for hourly aggregation...")
    df = pl.read_parquet(paths["ems_cleaned_parquet"])

    # Filter to hourly start date
    start_dt = dt.datetime.fromisoformat(hourly_start)
    df = df.filter(pl.col("incident_datetime") >= start_dt)

    # Filter to rows with valid geography
    if geo_col in df.columns:
        df = df.filter(pl.col(geo_col).is_not_null() & (pl.col(geo_col) != ""))
    else:
        logger.error(f"Geography column '{geo_col}' not found in data")
        return

    # Filter out tiny/invalid geo areas (< 1000 incidents total)
    geo_counts = df.group_by(geo_col).agg(pl.len().alias("_n"))
    valid_geos = geo_counts.filter(pl.col("_n") >= 1000)[geo_col].to_list()
    df = df.filter(pl.col(geo_col).is_in(valid_geos))

    logger.info(
        f"[{city}] Rows after filtering ({hourly_start}+, valid {geo_col}): {df.height:,}"
    )
    logger.info(f"[{city}] Valid geography units: {len(valid_geos)}")

    # Build a geography → region mapping if region column exists
    geo_region_map = None
    if region_col and region_col in df.columns:
        geo_region_map = (
            df.group_by(geo_col)
            .agg(pl.col(region_col).mode().first().alias(region_col))
        )

    # Build aggregation expressions
    agg_exprs = [
        pl.len().alias("incident_count"),
        pl.col("dispatch_response_seconds")
        .filter(pl.col("valid_dispatch_time"))
        .mean()
        .alias("avg_dispatch_seconds"),
        pl.col("incident_response_seconds")
        .filter(pl.col("valid_incident_time"))
        .mean()
        .alias("avg_response_seconds"),
        pl.col("is_life_threatening").sum().alias("life_threatening_count"),
    ]

    # NYC-specific: severity breakdown
    if "initial_severity_level_code" in df.columns:
        for s in range(1, 10):
            agg_exprs.append(
                (pl.col("initial_severity_level_code") == str(s))
                .sum()
                .alias(f"severity_{s}_count")
            )

    # Truncate to hour and aggregate
    hourly = (
        df.with_columns(
            pl.col("incident_datetime").dt.truncate("1h").alias("hour")
        )
        .group_by(["hour", geo_col])
        .agg(agg_exprs)
        .sort(["hour", geo_col])
    )

    # Fill missing hour-geography combinations with zeros
    end_dt = dt.datetime.fromisoformat(data_end + "T23:00:00")
    hour_range = pl.datetime_range(
        start_dt, end_dt, interval="1h", eager=True
    )
    geo_series = pl.Series(geo_col, valid_geos)

    # Cross join: all hours × all geographies
    scaffold = pl.DataFrame({"hour": hour_range}).join(
        pl.DataFrame({geo_col: geo_series}), how="cross"
    )

    hourly = scaffold.join(
        hourly, on=["hour", geo_col], how="left"
    ).with_columns(
        pl.col("incident_count").fill_null(0)
    )

    # Join region column if available
    if geo_region_map is not None:
        hourly = hourly.join(geo_region_map, on=geo_col, how="left")

    hourly.write_parquet(output_path)
    logger.info(f"[{city}] Hourly by {geo_col}: {hourly.height:,} rows → {output_path}")
    logger.info(f"Hour range: {hourly['hour'].min()} to {hourly['hour'].max()}")
    logger.info(
        f"Avg hourly incidents (per {geo_col}): "
        f"{hourly['incident_count'].mean():.1f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aggregate EMS data")
    parser.add_argument(
        "--city", default=CITY, choices=list(CITY_CONFIGS),
        help="City to aggregate data for",
    )
    args = parser.parse_args()
    aggregate_daily_citywide(args.city)
    aggregate_hourly_geo(args.city)
