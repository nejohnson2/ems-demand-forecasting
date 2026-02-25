"""
Clean raw EMS CSV and convert to Parquet.

Uses Polars lazy evaluation to handle 28.7M rows efficiently.
Performs type casting, null handling, borough validation, and
data quality logging.
"""
import polars as pl

from config.logging_config import setup_logging
from config.settings import (
    BOROUGHS,
    EMS_CLEANED_PARQUET,
    EMS_RAW_CSV,
    INTERIM_DIR,
)

logger = setup_logging("processing.clean_ems")

# Columns to keep (drop redundant/unused fields for storage efficiency)
KEEP_COLUMNS = [
    "CAD_INCIDENT_ID",
    "INCIDENT_DATETIME",
    "INITIAL_CALL_TYPE",
    "INITIAL_SEVERITY_LEVEL_CODE",
    "FINAL_CALL_TYPE",
    "FINAL_SEVERITY_LEVEL_CODE",
    "FIRST_ASSIGNMENT_DATETIME",
    "FIRST_ON_SCENE_DATETIME",
    "INCIDENT_CLOSE_DATETIME",
    "VALID_DISPATCH_RSPNS_TIME_INDC",
    "DISPATCH_RESPONSE_SECONDS_QY",
    "VALID_INCIDENT_RSPNS_TIME_INDC",
    "INCIDENT_RESPONSE_SECONDS_QY",
    "INCIDENT_TRAVEL_TM_SECONDS_QY",
    "HELD_INDICATOR",
    "INCIDENT_DISPOSITION_CODE",
    "BOROUGH",
    "INCIDENT_DISPATCH_AREA",
    "ZIPCODE",
    "REOPEN_INDICATOR",
    "SPECIAL_EVENT_INDICATOR",
    "STANDBY_INDICATOR",
    "TRANSFER_INDICATOR",
]


def clean_ems_data() -> None:
    """Clean raw EMS CSV and write to Parquet."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    if not EMS_RAW_CSV.exists():
        logger.error(f"Raw EMS CSV not found: {EMS_RAW_CSV}")
        logger.error("Run `make download-ems` first.")
        return

    logger.info(f"Reading raw CSV: {EMS_RAW_CSV}")
    logger.info("Using Polars lazy evaluation for memory-efficient processing...")

    # Scan CSV lazily — does not load into memory
    lf = pl.scan_csv(
        EMS_RAW_CSV,
        try_parse_dates=False,  # We'll parse dates manually for control
        infer_schema_length=10000,
        low_memory=True,
    )

    # Get raw schema info
    schema = lf.collect_schema()
    logger.info(f"Raw columns: {len(schema)}")

    # Select, type-cast, and validate
    lf_cleaned = (
        lf
        # Select only the columns we need
        .select([
            col for col in KEEP_COLUMNS if col in schema.names()
        ])
        # Parse datetime columns
        .with_columns(
            pl.col("INCIDENT_DATETIME")
            .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
            .alias("incident_datetime"),
        )
        # Drop rows with null incident_datetime (critical field)
        .filter(pl.col("incident_datetime").is_not_null())
        # Parse other datetime columns
        .with_columns(
            pl.col("FIRST_ASSIGNMENT_DATETIME")
            .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
            .alias("first_assignment_datetime"),
            pl.col("FIRST_ON_SCENE_DATETIME")
            .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
            .alias("first_on_scene_datetime"),
            pl.col("INCIDENT_CLOSE_DATETIME")
            .str.to_datetime("%m/%d/%Y %I:%M:%S %p", strict=False)
            .alias("incident_close_datetime"),
        )
        # Rename and type-cast other columns
        .with_columns(
            pl.col("CAD_INCIDENT_ID").cast(pl.Utf8).alias("cad_incident_id"),
            pl.col("INITIAL_CALL_TYPE")
            .str.strip_chars()
            .alias("initial_call_type"),
            pl.col("INITIAL_SEVERITY_LEVEL_CODE")
            .cast(pl.Utf8)
            .str.strip_chars()
            .alias("initial_severity_level_code"),
            pl.col("FINAL_CALL_TYPE")
            .str.strip_chars()
            .alias("final_call_type"),
            pl.col("FINAL_SEVERITY_LEVEL_CODE")
            .cast(pl.Utf8)
            .str.strip_chars()
            .alias("final_severity_level_code"),
            pl.col("DISPATCH_RESPONSE_SECONDS_QY")
            .cast(pl.Float64, strict=False)
            .alias("dispatch_response_seconds"),
            pl.col("INCIDENT_RESPONSE_SECONDS_QY")
            .cast(pl.Float64, strict=False)
            .alias("incident_response_seconds"),
            pl.col("INCIDENT_TRAVEL_TM_SECONDS_QY")
            .cast(pl.Float64, strict=False)
            .alias("incident_travel_seconds"),
            pl.col("BOROUGH")
            .str.to_uppercase()
            .str.strip_chars()
            .alias("borough"),
            pl.col("INCIDENT_DISPATCH_AREA")
            .str.strip_chars()
            .alias("dispatch_area"),
            pl.col("ZIPCODE")
            .cast(pl.Utf8)
            .str.strip_chars()
            .alias("zipcode"),
            pl.col("INCIDENT_DISPOSITION_CODE")
            .cast(pl.Utf8)
            .str.strip_chars()
            .alias("disposition_code"),
            # Boolean indicators
            (pl.col("VALID_DISPATCH_RSPNS_TIME_INDC") == "Y")
            .alias("valid_dispatch_time"),
            (pl.col("VALID_INCIDENT_RSPNS_TIME_INDC") == "Y")
            .alias("valid_incident_time"),
            (pl.col("HELD_INDICATOR") == "Y").alias("is_held"),
            (pl.col("REOPEN_INDICATOR") == "Y").alias("is_reopen"),
            (pl.col("SPECIAL_EVENT_INDICATOR") == "Y").alias("is_special_event"),
            (pl.col("STANDBY_INDICATOR") == "Y").alias("is_standby"),
            (pl.col("TRANSFER_INDICATOR") == "Y").alias("is_transfer"),
        )
        # Select final columns (clean names)
        .select([
            "cad_incident_id",
            "incident_datetime",
            "initial_call_type",
            "initial_severity_level_code",
            "final_call_type",
            "final_severity_level_code",
            "first_assignment_datetime",
            "first_on_scene_datetime",
            "incident_close_datetime",
            "dispatch_response_seconds",
            "incident_response_seconds",
            "incident_travel_seconds",
            "valid_dispatch_time",
            "valid_incident_time",
            "borough",
            "dispatch_area",
            "zipcode",
            "disposition_code",
            "is_held",
            "is_reopen",
            "is_special_event",
            "is_standby",
            "is_transfer",
        ])
        .sort("incident_datetime")
    )

    # Collect (execute the lazy query)
    logger.info("Executing cleaning pipeline (this may take several minutes)...")
    df = lf_cleaned.collect(streaming=True)

    logger.info(f"Cleaned rows: {df.height:,}")
    logger.info(f"Columns: {df.width}")

    # Log data quality metrics
    _log_quality_metrics(df)

    # Write to Parquet
    df.write_parquet(EMS_CLEANED_PARQUET)
    parquet_size_mb = EMS_CLEANED_PARQUET.stat().st_size / (1024**2)
    logger.info(f"Written to {EMS_CLEANED_PARQUET} ({parquet_size_mb:.0f} MB)")


def _log_quality_metrics(df: pl.DataFrame) -> None:
    """Log data quality summary statistics."""
    # Date range
    dt_min = df["incident_datetime"].min()
    dt_max = df["incident_datetime"].max()
    logger.info(f"Date range: {dt_min} to {dt_max}")

    # Null percentages
    null_pcts = {
        col: round(df[col].null_count() / df.height * 100, 1)
        for col in df.columns
        if df[col].null_count() > 0
    }
    if null_pcts:
        logger.info("Null percentages:")
        for col, pct in sorted(null_pcts.items(), key=lambda x: -x[1]):
            logger.info(f"  {col}: {pct}%")

    # Borough distribution
    borough_counts = (
        df.group_by("borough")
        .agg(pl.count().alias("count"))
        .sort("count", descending=True)
    )
    logger.info("Borough distribution:")
    for row in borough_counts.iter_rows(named=True):
        pct = row["count"] / df.height * 100
        logger.info(f"  {row['borough']}: {row['count']:,} ({pct:.1f}%)")

    # Year distribution
    year_counts = (
        df.with_columns(pl.col("incident_datetime").dt.year().alias("year"))
        .group_by("year")
        .agg(pl.count().alias("count"))
        .sort("year")
    )
    logger.info("Rows per year:")
    for row in year_counts.iter_rows(named=True):
        logger.info(f"  {row['year']}: {row['count']:,}")


if __name__ == "__main__":
    clean_ems_data()
