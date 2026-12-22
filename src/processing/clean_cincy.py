"""
Clean raw Cincinnati Fire Incidents CSV and convert to Parquet.

Filters to EMS incidents only (ALS/BLS call types), parses timestamps,
computes response times, and produces a schema aligned with the NYC pipeline.

Cincinnati severity mapping:
- cfd_incident_type = "ALS" (Advanced Life Support) → is_life_threatening = True
- cfd_incident_type = "BLS" (Basic Life Support) → is_life_threatening = False

The Cincinnati data is already incident-level (one row per incident),
so no deduplication is needed.
"""
import argparse

import polars as pl

from config.logging_config import setup_logging
from config.settings import CITY, city_paths

logger = setup_logging("processing.clean_cincy")


def _parse_timestamp(col_name: str, alias: str) -> pl.Expr:
    """
    Parse a timestamp column in US format: MM/DD/YYYY HH:MM:SS AM/PM.
    """
    return (
        pl.col(col_name)
        .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
        .alias(alias)
    )


def clean_cincy_data(city: str = "cincy") -> None:
    """Clean Cincinnati fire incidents CSV: filter to EMS (ALS/BLS)."""
    paths = city_paths(city)
    raw_csv = paths["ems_raw_csv"]
    cleaned_parquet = paths["ems_cleaned_parquet"]

    cleaned_parquet.parent.mkdir(parents=True, exist_ok=True)

    if not raw_csv.exists():
        logger.error(f"Raw Cincinnati CSV not found: {raw_csv}")
        logger.error("Run `make download-ems-cincy` first.")
        return

    logger.info(f"Reading raw Cincinnati CSV: {raw_csv}")

    lf = pl.scan_csv(
        raw_csv,
        try_parse_dates=False,
        infer_schema_length=50000,
        low_memory=True,
        schema_overrides={
            "BEAT": pl.Utf8,
            "INCIDENT_TYPE_ID": pl.Utf8,
            "DISPOSITION_TEXT": pl.Utf8,
            "EVENT_NUMBER": pl.Utf8,
        },
    )

    schema = lf.collect_schema()
    logger.info(f"Raw columns ({len(schema)}): {schema.names()}")

    # Normalize column names to lowercase
    lf = lf.rename({col: col.lower() for col in schema.names()})

    # Filter to EMS incidents only (ALS and BLS)
    lf_ems = lf.filter(
        pl.col("cfd_incident_type")
        .str.strip_chars()
        .str.to_uppercase()
        .is_in(["ALS", "BLS"])
    )

    # Parse datetime columns and clean string fields
    lf_ems = lf_ems.with_columns(
        # Timestamps
        _parse_timestamp("create_time_incident", "incident_datetime"),
        _parse_timestamp("dispatch_time_primary_unit", "first_assignment_datetime"),
        _parse_timestamp("arrival_time_primary_unit", "first_on_scene_datetime"),
        _parse_timestamp("closed_time_incident", "incident_close_datetime"),
        # Clean string columns
        pl.col("cfd_incident_type")
        .str.strip_chars()
        .str.to_uppercase()
        .alias("call_type"),
        pl.col("beat")
        .cast(pl.Utf8)
        .str.strip_chars()
        .alias("beat"),
        pl.col("neighborhood")
        .str.strip_chars()
        .alias("neighborhood"),
    )

    # Drop rows with null incident_datetime (critical field)
    lf_ems = lf_ems.filter(pl.col("incident_datetime").is_not_null())

    logger.info("Collecting filtered EMS incidents...")
    df_ems = lf_ems.collect(engine="streaming")
    logger.info(f"EMS incident rows: {df_ems.height:,}")

    # Data is already incident-level — no deduplication needed
    df_incidents = df_ems.sort("incident_datetime")

    # Compute response times in seconds
    df_incidents = df_incidents.with_columns(
        # Dispatch response: dispatch - creation
        (
            (pl.col("first_assignment_datetime") - pl.col("incident_datetime"))
            .dt.total_seconds()
        ).alias("dispatch_response_seconds"),
        # Incident response: on-scene - creation
        (
            (pl.col("first_on_scene_datetime") - pl.col("incident_datetime"))
            .dt.total_seconds()
        ).alias("incident_response_seconds"),
    )

    # Map severity: ALS → life-threatening, BLS → not
    df_incidents = df_incidents.with_columns(
        (pl.col("call_type") == "ALS").alias("is_life_threatening"),
    )

    # Add valid time indicators (non-null and non-negative)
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

    # Select final schema aligned with other cities
    # Build a synthetic incident_id from timestamp + beat (no native ID in dataset)
    df_incidents = df_incidents.with_row_index("_row_idx")
    df_final = df_incidents.select([
        pl.concat_str([
            pl.col("incident_datetime").dt.strftime("%Y%m%d%H%M%S"),
            pl.lit("_"),
            pl.col("_row_idx").cast(pl.Utf8),
        ]).alias("incident_id"),
        "incident_datetime",
        "first_assignment_datetime",
        "first_on_scene_datetime",
        "incident_close_datetime",
        "call_type",
        "dispatch_response_seconds",
        "incident_response_seconds",
        "valid_dispatch_time",
        "valid_incident_time",
        "is_life_threatening",
        "beat",
        "neighborhood",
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

    # Beat distribution (top 10)
    area_counts = (
        df.group_by("beat")
        .agg(pl.len().alias("count"))
        .sort("count", descending=True)
    )
    logger.info(f"Unique beats: {area_counts.height}")
    logger.info("Top 10 beats:")
    for row in area_counts.head(10).iter_rows(named=True):
        logger.info(f"  {row['beat']}: {row['count']:,}")

    # Neighborhood distribution (top 10)
    nbr_counts = (
        df.group_by("neighborhood")
        .agg(pl.len().alias("count"))
        .sort("count", descending=True)
    )
    logger.info(f"Unique neighborhoods: {nbr_counts.height}")
    logger.info("Top 10 neighborhoods:")
    for row in nbr_counts.head(10).iter_rows(named=True):
        logger.info(f"  {row['neighborhood']}: {row['count']:,}")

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
    parser = argparse.ArgumentParser(description="Clean Cincinnati EMS data")
    parser.add_argument("--city", default="cincy", choices=["cincy"])
    args = parser.parse_args()
    clean_cincy_data(args.city)
