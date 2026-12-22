"""
Clean raw LA Fire Department Response Metrics CSV and convert to Parquet.

Filters to EMS-only incidents (ppe_level='EMS'), deduplicates from
unit-level to incident-level, converts GMT timestamps to local time,
and produces a schema aligned with the NYC pipeline.

LA severity mapping:
- emergency_dispatch_code = "Emergency" → is_life_threatening = True
- emergency_dispatch_code = "Non-Emergency" → is_life_threatening = False
"""
import argparse

import polars as pl

from config.logging_config import setup_logging
from config.settings import CITY, city_paths

logger = setup_logging("processing.clean_la")


def clean_la_data(city: str = "la") -> None:
    """Clean LA response metrics CSV: filter to EMS, dedup to incident-level."""
    paths = city_paths(city)
    raw_csv = paths["ems_raw_csv"]
    cleaned_parquet = paths["ems_cleaned_parquet"]

    cleaned_parquet.parent.mkdir(parents=True, exist_ok=True)

    if not raw_csv.exists():
        logger.error(f"Raw LA CSV not found: {raw_csv}")
        logger.error("Run `make download-ems-la` first.")
        return

    logger.info(f"Reading raw LA CSV: {raw_csv}")

    lf = pl.scan_csv(
        raw_csv,
        try_parse_dates=False,
        infer_schema_length=10000,
        low_memory=True,
    )

    schema = lf.collect_schema()
    logger.info(f"Raw columns ({len(schema)}): {schema.names()}")

    # Filter to EMS-only incidents
    lf_ems = lf.filter(
        pl.col("PPE Level").str.strip_chars().str.to_uppercase() == "EMS"
    )

    # Parse and clean columns
    # LA timestamps are in GMT — we'll convert after collection
    lf_ems = lf_ems.with_columns(
        # Timestamps (GMT) — try multiple formats
        pl.col("Incident Creation Time (GMT)")
        .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
        .alias("incident_creation_gmt"),
        pl.col("Time of Dispatch (GMT)")
        .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
        .alias("dispatch_gmt"),
        pl.col("En Route Time (GMT)")
        .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
        .alias("en_route_gmt"),
        pl.col("On Scene Time (GMT)")
        .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
        .alias("on_scene_gmt"),
        # Clean string columns
        pl.col("Randomized Incident Number")
        .cast(pl.Utf8)
        .str.strip_chars()
        .alias("incident_number"),
        pl.col("First In District")
        .cast(pl.Utf8)
        .str.strip_chars()
        .alias("first_in_district"),
        pl.col("Emergency Dispatch Code")
        .str.strip_chars()
        .alias("emergency_dispatch_code"),
        pl.col("Dispatch Status")
        .str.strip_chars()
        .alias("dispatch_status"),
        pl.col("Unit Type")
        .str.strip_chars()
        .alias("unit_type"),
        pl.col("Dispatch Sequence")
        .cast(pl.Utf8)
        .str.strip_chars()
        .alias("dispatch_sequence"),
    )

    # Drop rows with null incident creation time
    lf_ems = lf_ems.filter(pl.col("incident_creation_gmt").is_not_null())

    logger.info("Collecting filtered EMS incidents...")
    df_ems = lf_ems.collect(streaming=True)
    logger.info(f"EMS rows (unit-level): {df_ems.height:,}")

    # Deduplicate: aggregate from unit-level to incident-level
    df_incidents = (
        df_ems
        .group_by("incident_number")
        .agg(
            # Timestamps: first (earliest) in GMT
            pl.col("incident_creation_gmt").min().alias("incident_creation_gmt"),
            pl.col("dispatch_gmt").min().alias("dispatch_gmt"),
            pl.col("en_route_gmt").min().alias("en_route_gmt"),
            pl.col("on_scene_gmt").min().alias("on_scene_gmt"),
            # Classification (take first)
            pl.col("emergency_dispatch_code").first().alias("emergency_dispatch_code"),
            pl.col("dispatch_status").first().alias("dispatch_status"),
            # Geography (take first)
            pl.col("first_in_district").first().alias("first_in_district"),
            # Unit count
            pl.len().alias("unit_count"),
        )
        .sort("incident_creation_gmt")
    )

    logger.info(f"Deduplicated to {df_incidents.height:,} incidents")

    # Convert GMT to local time (America/Los_Angeles)
    # Polars supports timezone conversion via dt.convert_time_zone
    for col in ["incident_creation_gmt", "dispatch_gmt", "en_route_gmt", "on_scene_gmt"]:
        df_incidents = df_incidents.with_columns(
            pl.col(col)
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/Los_Angeles")
            .dt.replace_time_zone(None)  # strip tz for downstream compatibility
            .alias(col.replace("_gmt", "_local"))
        )

    # Compute response times in seconds (using local times, durations are tz-invariant)
    df_incidents = df_incidents.with_columns(
        (
            (pl.col("dispatch_local") - pl.col("incident_creation_local"))
            .dt.total_seconds()
        ).alias("dispatch_response_seconds"),
        (
            (pl.col("on_scene_local") - pl.col("incident_creation_local"))
            .dt.total_seconds()
        ).alias("incident_response_seconds"),
        (
            (pl.col("on_scene_local") - pl.col("en_route_local"))
            .dt.total_seconds()
        ).alias("incident_travel_seconds"),
    )

    # Map severity: "Emergency" → life-threatening
    df_incidents = df_incidents.with_columns(
        (pl.col("emergency_dispatch_code").str.to_lowercase() == "emergency")
        .alias("is_life_threatening"),
    )

    # Add valid time indicators
    df_incidents = df_incidents.with_columns(
        (
            pl.col("dispatch_response_seconds").is_not_null()
            & (pl.col("dispatch_response_seconds") >= 0)
        ).alias("valid_dispatch_time"),
        (
            pl.col("incident_response_seconds").is_not_null()
            & (pl.col("incident_response_seconds") >= 0)
        ).alias("valid_incident_time"),
    )

    # Select final schema
    df_final = df_incidents.select([
        pl.col("incident_number").alias("incident_id"),
        pl.col("incident_creation_local").alias("incident_datetime"),
        pl.col("dispatch_local").alias("first_assignment_datetime"),
        pl.col("on_scene_local").alias("first_on_scene_datetime"),
        pl.lit(None).cast(pl.Datetime).alias("incident_close_datetime"),
        "emergency_dispatch_code",
        "dispatch_response_seconds",
        "incident_response_seconds",
        "incident_travel_seconds",
        "valid_dispatch_time",
        "valid_incident_time",
        "is_life_threatening",
        "first_in_district",
        "dispatch_status",
        "unit_count",
    ])

    _log_quality_metrics(df_final)

    df_final.write_parquet(cleaned_parquet)
    parquet_size_mb = cleaned_parquet.stat().st_size / (1024**2)
    logger.info(f"Written to {cleaned_parquet} ({parquet_size_mb:.0f} MB)")


def _log_quality_metrics(df: pl.DataFrame) -> None:
    """Log data quality summary statistics."""
    dt_min = df["incident_datetime"].min()
    dt_max = df["incident_datetime"].max()
    logger.info(f"Date range: {dt_min} to {dt_max}")

    null_pcts = {
        col: round(df[col].null_count() / df.height * 100, 1)
        for col in df.columns
        if df[col].null_count() > 0
    }
    if null_pcts:
        logger.info("Null percentages:")
        for col, pct in sorted(null_pcts.items(), key=lambda x: -x[1]):
            logger.info(f"  {col}: {pct}%")

    # Life-threatening distribution
    lt_count = df.filter(pl.col("is_life_threatening")).height
    logger.info(
        f"Life-threatening incidents: {lt_count:,} ({lt_count / df.height * 100:.1f}%)"
    )

    # District distribution (top 10)
    area_counts = (
        df.group_by("first_in_district")
        .agg(pl.len().alias("count"))
        .sort("count", descending=True)
    )
    logger.info(f"Unique districts: {area_counts.height}")
    logger.info("Top 10 districts:")
    for row in area_counts.head(10).iter_rows(named=True):
        logger.info(f"  {row['first_in_district']}: {row['count']:,}")

    # Year distribution
    year_counts = (
        df.with_columns(pl.col("incident_datetime").dt.year().alias("year"))
        .group_by("year")
        .agg(pl.len().alias("count"))
        .sort("year")
    )
    logger.info("Rows per year:")
    for row in year_counts.iter_rows(named=True):
        logger.info(f"  {row['year']}: {row['count']:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean LA EMS data")
    parser.add_argument("--city", default="la", choices=["la"])
    args = parser.parse_args()
    clean_la_data(args.city)
