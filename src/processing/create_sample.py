"""
Create sample datasets for development mode.

Takes the last 2 years of data (2023-2025) for fast iteration.
"""
import datetime as dt

import polars as pl

from config.logging_config import setup_logging
from config.settings import EMS_CLEANED_PARQUET, SAMPLE_DIR

logger = setup_logging("processing.create_sample")

SAMPLE_START = dt.datetime(2023, 1, 1)


def create_samples() -> None:
    """Create sample datasets from cleaned EMS data."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    if not EMS_CLEANED_PARQUET.exists():
        logger.error(f"Cleaned EMS data not found: {EMS_CLEANED_PARQUET}")
        logger.error("Run `make clean-data` first.")
        return

    logger.info(f"Creating sample datasets (from {SAMPLE_START.date()})...")
    df = pl.read_parquet(EMS_CLEANED_PARQUET)
    sample = df.filter(pl.col("incident_datetime") >= SAMPLE_START)

    output_path = SAMPLE_DIR / "ems_sample.parquet"
    sample.write_parquet(output_path)
    logger.info(
        f"EMS sample: {sample.height:,} rows "
        f"(from {df.height:,} total) → {output_path}"
    )


if __name__ == "__main__":
    create_samples()
