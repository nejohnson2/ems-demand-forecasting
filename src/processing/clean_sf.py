"""
Clean raw San Francisco Fire Calls for Service CSV and convert to Parquet.

Filters to Medical Incidents only, deduplicates from unit-level to
incident-level, and produces a schema aligned with the NYC pipeline.

SF severity mapping:
- call_type_group = "Potentially Life-Threatening" → is_life_threatening = True
  (Code 3 dispatches: lights & sirens, paramedic response required)
- call_type_group = "Non Life-threatening" → is_life_threatening = False
"""
import argparse

import polars as pl

from config.logging_config import setup_logging
from config.settings import CITY, city_paths

logger = setup_logging("processing.clean_sf")


def clean_sf_data(city: str = "sf") -> None:
    """Clean SF fire calls CSV: filter to medical, dedup to incident-level."""
    paths = city_paths(city)
    raw_csv = paths["ems_raw_csv"]
    cleaned_parquet = paths["ems_cleaned_parquet"]

    cleaned_parquet.parent.mkdir(parents=True, exist_ok=True)

    if not raw_csv.exists():
        logger.error(f"Raw SF CSV not found: {raw_csv}")
        logger.error("Run `make download-ems-sf` first.")
        return

    logger.info(f"Reading raw SF CSV: {raw_csv}")

    lf = pl.scan_csv(
        raw_csv,
        try_parse_dates=False,
        infer_schema_length=50000,
        low_memory=True,
        schema_overrides={
            "Zipcode of Incident": pl.Utf8,
            "Box": pl.Utf8,
            "Station Area": pl.Utf8,
            "Battalion": pl.Utf8,
            "Original Priority": pl.Utf8,
            "Priority": pl.Utf8,
            "Final Priority": pl.Utf8,
            "Number of Alarms": pl.Utf8,
            "Unit sequence in call dispatch": pl.Utf8,
            "Fire Prevention District": pl.Utf8,
            "Supervisor District": pl.Utf8,
        },
    )

    schema = lf.collect_schema()
    logger.info(f"Raw columns ({len(schema)}): {schema.names()}")

    # Filter to Medical Incidents only (excludes Structure Fire, Alarms, etc.)
    lf_medical = lf.filter(
        pl.col("Call Type").str.strip_chars() == "Medical Incident"
    )

    # Parse datetime columns
    # SF format: MM/DD/YYYY HH:MM:SS AM/PM
    lf_medical = lf_medical.with_columns(
        pl.col("Received DtTm")
        .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
        .alias("received_dttm"),
        pl.col("Dispatch DtTm")
        .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
        .alias("dispatch_dttm"),
        pl.col("Response DtTm")
        .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
        .alias("response_dttm"),
        pl.col("On Scene DtTm")
        .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
        .alias("on_scene_dttm"),
        pl.col("Transport DtTm")
        .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
        .alias("transport_dttm"),
        pl.col("Available DtTm")
        .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
        .alias("available_dttm"),
        # Clean string columns
        pl.col("Call Number").cast(pl.Utf8).str.strip_chars().alias("call_number"),
        pl.col("Call Type").str.strip_chars().alias("call_type"),
        pl.col("Call Type Group").str.strip_chars().alias("call_type_group"),
        pl.col("Call Final Disposition").str.strip_chars().alias("disposition_code"),
        pl.col("Original Priority").cast(pl.Utf8).str.strip_chars().alias("original_priority"),
        pl.col("Final Priority").cast(pl.Utf8).str.strip_chars().alias("final_priority"),
        pl.col("Zipcode of Incident").str.strip_chars().str.replace(r"\.0$", "").alias("zipcode"),
        pl.col("Neighborhooods - Analysis Boundaries")
        .str.strip_chars()
        .alias("neighborhood"),
        pl.col("Station Area").cast(pl.Utf8).str.strip_chars().alias("station_area"),
        pl.col("Battalion").str.strip_chars().alias("battalion"),
        pl.col("ALS Unit").alias("als_unit"),
    )

    # Drop rows with null received_dttm (critical field)
    lf_medical = lf_medical.filter(pl.col("received_dttm").is_not_null())

    logger.info("Collecting filtered medical incidents...")
    df_medical = lf_medical.collect(engine="streaming")
    logger.info(f"Medical incident rows (unit-level): {df_medical.height:,}")

    # Deduplicate: aggregate from unit-level to incident-level
    # Group by call_number, take earliest dispatch/on-scene times
    df_incidents = (
        df_medical
        .group_by("call_number")
        .agg(
            # Timestamps: first (earliest)
            pl.col("received_dttm").min().alias("incident_datetime"),
            pl.col("dispatch_dttm").min().alias("first_assignment_datetime"),
            pl.col("on_scene_dttm").min().alias("first_on_scene_datetime"),
            pl.col("available_dttm").max().alias("incident_close_datetime"),
            # Call classification (take first non-null)
            pl.col("call_type").first().alias("call_type"),
            pl.col("call_type_group").first().alias("call_type_group"),
            pl.col("original_priority").first().alias("original_priority"),
            pl.col("final_priority").first().alias("final_priority"),
            pl.col("disposition_code").first().alias("disposition_code"),
            # Geography (take first non-null)
            pl.col("zipcode").first().alias("zipcode"),
            pl.col("neighborhood").first().alias("neighborhood"),
            pl.col("station_area").first().alias("station_area"),
            pl.col("battalion").first().alias("battalion"),
            # Was any unit ALS?
            pl.col("als_unit").any().alias("als_unit"),
            # Unit count
            pl.len().alias("unit_count"),
        )
        .sort("incident_datetime")
    )

    logger.info(f"Deduplicated to {df_incidents.height:,} incidents")

    # Compute response times in seconds
    df_incidents = df_incidents.with_columns(
        # Dispatch response: dispatch - received
        (
            (pl.col("first_assignment_datetime") - pl.col("incident_datetime"))
            .dt.total_seconds()
        ).alias("dispatch_response_seconds"),
        # Incident response: on-scene - received
        (
            (pl.col("first_on_scene_datetime") - pl.col("incident_datetime"))
            .dt.total_seconds()
        ).alias("incident_response_seconds"),
        # Travel time: on-scene - dispatch
        (
            (pl.col("first_on_scene_datetime") - pl.col("first_assignment_datetime"))
            .dt.total_seconds()
        ).alias("incident_travel_seconds"),
    )

    # Map severity: "Potentially Life-Threatening" → True
    df_incidents = df_incidents.with_columns(
        (pl.col("call_type_group") == "Potentially Life-Threatening")
        .alias("is_life_threatening"),
    )

    # Add valid time indicators (non-null and positive)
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
        pl.col("call_number").alias("incident_id"),
        "incident_datetime",
        "call_type",
        "call_type_group",
        "original_priority",
        "final_priority",
        "first_assignment_datetime",
        "first_on_scene_datetime",
        "incident_close_datetime",
        "dispatch_response_seconds",
        "incident_response_seconds",
        "incident_travel_seconds",
        "valid_dispatch_time",
        "valid_incident_time",
        "is_life_threatening",
        "neighborhood",
        "station_area",
        "battalion",
        "zipcode",
        "disposition_code",
        "als_unit",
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

    # Station area distribution (top 10)
    area_counts = (
        df.group_by("station_area")
        .agg(pl.len().alias("count"))
        .sort("count", descending=True)
    )
    logger.info(f"Unique station areas: {area_counts.height}")
    logger.info("Top 10 station areas:")
    for row in area_counts.head(10).iter_rows(named=True):
        logger.info(f"  {row['station_area']}: {row['count']:,}")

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
    parser = argparse.ArgumentParser(description="Clean SF EMS data")
    parser.add_argument("--city", default="sf", choices=["sf"])
    args = parser.parse_args()
    clean_sf_data(args.city)
