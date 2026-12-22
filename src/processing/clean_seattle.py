"""
Clean raw Seattle Real Time Fire 911 Calls CSV and convert to Parquet.

Filters to EMS-related calls (Aid Response, Medic Response, Trans to AMR),
deduplicates on Incident Number, and produces a schema aligned with
the multi-city pipeline.

Seattle severity mapping:
- Type contains "Medic" (ALS-level paramedic response) -> is_life_threatening = True
- Type contains "Aid" or "Trans to AMR" (BLS-level) -> is_life_threatening = False

Note: Seattle data has only one timestamp per record (dispatch/creation time).
Response time fields (first_assignment_datetime, first_on_scene_datetime, etc.)
are set to null. The dataset lacks a native station/zone field; the "station"
geography column is set to "ALL" as a placeholder for future derivation.
"""
import argparse

import polars as pl

from config.logging_config import setup_logging
from config.settings import CITY, city_paths

logger = setup_logging("processing.clean_seattle")


def clean_seattle_data(city: str = "seattle") -> None:
    """Clean Seattle Fire 911 CSV: filter to EMS, dedup to incident-level."""
    paths = city_paths(city)
    raw_csv = paths["ems_raw_csv"]
    cleaned_parquet = paths["ems_cleaned_parquet"]

    cleaned_parquet.parent.mkdir(parents=True, exist_ok=True)

    if not raw_csv.exists():
        logger.error(f"Raw Seattle CSV not found: {raw_csv}")
        logger.error("Run `make download-ems-seattle` first.")
        return

    logger.info(f"Reading raw Seattle CSV: {raw_csv}")

    lf = pl.scan_csv(
        raw_csv,
        try_parse_dates=False,
        infer_schema_length=50000,
        low_memory=True,
        schema_overrides={
            "Address": pl.Utf8,
            "Type": pl.Utf8,
            "Datetime": pl.Utf8,
            "Latitude": pl.Float64,
            "Longitude": pl.Float64,
            "Report Location": pl.Utf8,
            "Incident Number": pl.Utf8,
        },
    )

    schema = lf.collect_schema()
    logger.info(f"Raw columns ({len(schema)}): {schema.names()}")

    # Log any extra columns beyond the expected set for future geography work
    expected_cols = {
        "Address", "Type", "Datetime", "Latitude", "Longitude",
        "Report Location", "Incident Number",
    }
    extra_cols = set(schema.names()) - expected_cols
    if extra_cols:
        logger.info(f"Extra columns found (potential geography fields): {sorted(extra_cols)}")

    # Filter to EMS-related calls:
    # "Aid Response", "Aid Response Yellow", "Medic Response",
    # "Medic Response- Loss of Consciousness", "Trans to AMR", etc.
    lf_ems = lf.filter(
        pl.col("Type").str.contains("(?i)Aid")
        | pl.col("Type").str.contains("(?i)Medic")
        | pl.col("Type").str.contains("(?i)Trans to AMR")
    )

    # Parse timestamp: US format "MM/DD/YYYY HH:MM:SS AM/PM"
    lf_ems = lf_ems.with_columns(
        pl.col("Datetime")
        .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
        .alias("incident_datetime"),
        # Clean string columns
        pl.col("Incident Number").str.strip_chars().alias("incident_number"),
        pl.col("Type").str.strip_chars().alias("call_type"),
        pl.col("Address").str.strip_chars().alias("address"),
        pl.col("Latitude").alias("latitude"),
        pl.col("Longitude").alias("longitude"),
    )

    # Drop rows with null incident_datetime (critical field)
    lf_ems = lf_ems.filter(pl.col("incident_datetime").is_not_null())

    logger.info("Collecting filtered EMS incidents...")
    df_ems = lf_ems.collect(engine="streaming")
    logger.info(f"EMS rows before dedup: {df_ems.height:,}")

    # Deduplicate on Incident Number (same incident may appear multiple times)
    # Sort by datetime first, then take first per incident
    df_incidents = (
        df_ems
        .sort("incident_datetime")
        .group_by("incident_number")
        .agg(
            pl.col("incident_datetime").first(),
            pl.col("call_type").first(),
            pl.col("address").first(),
            pl.col("latitude").first(),
            pl.col("longitude").first(),
        )
        .sort("incident_datetime")
    )

    logger.info(f"Deduplicated to {df_incidents.height:,} incidents")

    # Map severity: "Medic" in type -> ALS / life-threatening
    df_incidents = df_incidents.with_columns(
        pl.col("call_type").str.contains("(?i)Medic").alias("is_life_threatening"),
    )

    # Placeholder geography column (no native station/zone in dataset)
    df_incidents = df_incidents.with_columns(
        pl.lit("ALL").alias("station"),
    )

    # Select final schema aligned with multi-city pipeline
    df_final = df_incidents.select([
        pl.col("incident_number").alias("incident_id"),
        "incident_datetime",
        pl.lit(None).cast(pl.Datetime("us")).alias("first_assignment_datetime"),
        pl.lit(None).cast(pl.Datetime("us")).alias("first_on_scene_datetime"),
        pl.lit(None).cast(pl.Datetime("us")).alias("incident_close_datetime"),
        "call_type",
        pl.lit(None).cast(pl.Float64).alias("dispatch_response_seconds"),
        pl.lit(None).cast(pl.Float64).alias("incident_response_seconds"),
        pl.lit(False).alias("valid_dispatch_time"),
        pl.lit(False).alias("valid_incident_time"),
        "is_life_threatening",
        "station",
        "address",
        "latitude",
        "longitude",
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
    if df.height > 0:
        lt_count = df.filter(pl.col("is_life_threatening")).height
        logger.info(
            f"Life-threatening incidents: {lt_count:,} ({lt_count / df.height * 100:.1f}%)"
        )
    else:
        logger.warning("No incidents in DataFrame — skipping quality metrics")

    # Station distribution (top 10)
    area_counts = (
        df.group_by("station")
        .agg(pl.len().alias("count"))
        .sort("count", descending=True)
    )
    logger.info(f"Unique stations: {area_counts.height}")
    logger.info("Top 10 stations:")
    for row in area_counts.head(10).iter_rows(named=True):
        logger.info(f"  {row['station']}: {row['count']:,}")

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
    parser = argparse.ArgumentParser(description="Clean Seattle EMS data")
    parser.add_argument("--city", default="seattle", choices=["seattle"])
    args = parser.parse_args()
    clean_seattle_data(args.city)
