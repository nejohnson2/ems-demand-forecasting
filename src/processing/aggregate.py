"""
Aggregate cleaned EMS data into time series.

Outputs:
1. ts_hourly_borough.parquet — incident counts per hour per borough
2. ts_daily_citywide.parquet — incident counts per day, all boroughs
"""
import datetime as dt

import polars as pl

from config.logging_config import setup_logging
from config.settings import (
    BOROUGHS,
    DATA_END,
    DATA_START,
    EMS_CLEANED_PARQUET,
    HOURLY_BOROUGH_START,
    PROCESSED_DIR,
)

logger = setup_logging("processing.aggregate")


def aggregate_daily_citywide() -> None:
    """Aggregate EMS incidents into daily citywide time series."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DIR / "ts_daily_citywide.parquet"

    logger.info("Loading cleaned EMS data...")
    df = pl.read_parquet(EMS_CLEANED_PARQUET)
    logger.info(f"Loaded {df.height:,} rows")

    # Aggregate by date
    daily = (
        df.with_columns(pl.col("incident_datetime").dt.date().alias("date"))
        .group_by("date")
        .agg(
            pl.count().alias("incident_count"),
            # Response times (only valid ones)
            pl.col("dispatch_response_seconds")
            .filter(pl.col("valid_dispatch_time"))
            .mean()
            .alias("avg_dispatch_seconds"),
            pl.col("incident_response_seconds")
            .filter(pl.col("valid_incident_time"))
            .mean()
            .alias("avg_response_seconds"),
            # Borough breakdown
            *[
                (pl.col("borough") == b).sum().alias(f"count_{_borough_key(b)}")
                for b in BOROUGHS
            ],
            # Severity breakdown
            *[
                (pl.col("initial_severity_level_code") == str(s))
                .sum()
                .alias(f"severity_{s}_count")
                for s in range(1, 10)
            ],
            # Key call type counts
            *[
                (pl.col("initial_call_type") == ct)
                .sum()
                .alias(f"calltype_{ct.lower()}_count")
                for ct in ["SICK", "INJURY", "EDP", "DIFFBR", "DRUG", "CARD"]
            ],
            # Indicators
            pl.col("is_held").sum().alias("held_count"),
            pl.col("is_special_event").sum().alias("special_event_count"),
        )
        .sort("date")
    )

    # Fill in any missing dates with zeros
    date_range = pl.date_range(
        dt.date.fromisoformat(DATA_START),
        dt.date.fromisoformat(DATA_END),
        interval="1d",
        eager=True,
    )
    date_df = pl.DataFrame({"date": date_range})

    daily = date_df.join(daily, on="date", how="left").with_columns(
        pl.col("incident_count").fill_null(0)
    )

    daily.write_parquet(output_path)
    logger.info(f"Daily citywide: {daily.height:,} rows → {output_path}")
    logger.info(
        f"Date range: {daily['date'].min()} to {daily['date'].max()}"
    )
    logger.info(
        f"Avg daily incidents: {daily['incident_count'].mean():.0f}"
    )


def aggregate_hourly_borough() -> None:
    """Aggregate EMS incidents into hourly per-borough time series."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DIR / "ts_hourly_borough.parquet"

    logger.info("Loading cleaned EMS data for hourly aggregation...")
    df = pl.read_parquet(EMS_CLEANED_PARQUET)

    # Filter to 2015+ where borough data is reliable
    start_dt = dt.datetime.fromisoformat(HOURLY_BOROUGH_START)
    df = df.filter(
        (pl.col("incident_datetime") >= start_dt)
        & pl.col("borough").is_in(BOROUGHS)
    )
    logger.info(f"Rows after filtering (2015+, valid borough): {df.height:,}")

    # Truncate to hour
    hourly = (
        df.with_columns(
            pl.col("incident_datetime").dt.truncate("1h").alias("hour")
        )
        .group_by(["hour", "borough"])
        .agg(
            pl.count().alias("incident_count"),
            pl.col("dispatch_response_seconds")
            .filter(pl.col("valid_dispatch_time"))
            .mean()
            .alias("avg_dispatch_seconds"),
            pl.col("incident_response_seconds")
            .filter(pl.col("valid_incident_time"))
            .mean()
            .alias("avg_response_seconds"),
            # Severity breakdown
            *[
                (pl.col("initial_severity_level_code") == str(s))
                .sum()
                .alias(f"severity_{s}_count")
                for s in range(1, 10)
            ],
        )
        .sort(["hour", "borough"])
    )

    # Fill missing hour-borough combinations with zeros
    end_dt = dt.datetime.fromisoformat(DATA_END + "T23:00:00")
    hour_range = pl.datetime_range(
        start_dt, end_dt, interval="1h", eager=True
    )
    borough_series = pl.Series("borough", BOROUGHS)

    # Cross join: all hours × all boroughs
    scaffold = pl.DataFrame({"hour": hour_range}).join(
        pl.DataFrame({"borough": borough_series}), how="cross"
    )

    hourly = scaffold.join(hourly, on=["hour", "borough"], how="left").with_columns(
        pl.col("incident_count").fill_null(0)
    )

    hourly.write_parquet(output_path)
    logger.info(f"Hourly by borough: {hourly.height:,} rows → {output_path}")
    logger.info(
        f"Hour range: {hourly['hour'].min()} to {hourly['hour'].max()}"
    )
    logger.info(
        f"Avg hourly incidents (per borough): "
        f"{hourly['incident_count'].mean():.1f}"
    )


def _borough_key(borough: str) -> str:
    """Convert borough name to a clean column key."""
    return borough.lower().replace(" / ", "_").replace(" ", "_")


if __name__ == "__main__":
    aggregate_daily_citywide()
    aggregate_hourly_borough()
