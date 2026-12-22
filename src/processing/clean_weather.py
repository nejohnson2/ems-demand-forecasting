"""
Parse and clean NOAA weather data into Parquet files for any configured city.

1. ISD-Lite (hourly): fixed-width format → weather_hourly.parquet
2. GHCN-Daily: CSV → weather_daily.parquet
"""
import argparse
import datetime as dt
from pathlib import Path

import polars as pl

from config.logging_config import setup_logging
from config.settings import CITY, CITY_CONFIGS, get_city_config, city_paths

logger = setup_logging("processing.clean_weather")

# ISD-Lite fixed-width column specs: (start, width, name, scale_factor)
ISD_LITE_COLUMNS = [
    (0, 4, "year", None),
    (5, 2, "month", None),
    (8, 2, "day", None),
    (11, 2, "hour", None),
    (13, 6, "air_temp", 10.0),  # ÷10 → °C
    (19, 6, "dew_point", 10.0),  # ÷10 → °C
    (25, 6, "sea_level_pressure", 10.0),  # ÷10 → hPa
    (31, 6, "wind_direction", 1.0),  # degrees
    (37, 6, "wind_speed", 10.0),  # ÷10 → m/s
    (43, 6, "sky_condition", 1.0),  # oktas
    (49, 6, "precip_1h", 10.0),  # ÷10 → mm
    (55, 6, "precip_6h", 10.0),  # ÷10 → mm
]


def clean_isd_lite(city: str | None = None) -> None:
    """Parse ISD-Lite fixed-width files into hourly Parquet."""
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    isd_station = cfg["isd_station"]
    data_start_year = int(cfg["data_start"][:4])
    data_end = cfg["data_end"]

    interim_dir = paths["interim_dir"]
    interim_dir.mkdir(parents=True, exist_ok=True)
    output_path = paths["weather_hourly_parquet"]

    isd_dir = paths["raw_dir"] / "weather" / "isd_lite"
    txt_files = sorted(isd_dir.glob(f"{isd_station}-*.txt"))
    if not txt_files:
        logger.error(f"[{city}] No ISD-Lite files found in {isd_dir}")
        logger.error("Run download-weather first.")
        return

    logger.info(f"[{city}] Parsing {len(txt_files)} ISD-Lite files...")
    all_rows = []

    for txt_file in txt_files:
        rows = _parse_isd_lite_file(txt_file)
        all_rows.extend(rows)

    logger.info(f"[{city}] Total hourly records parsed: {len(all_rows):,}")

    df = pl.DataFrame(all_rows)

    # Create proper datetime
    df = df.with_columns(
        pl.datetime(
            pl.col("year"),
            pl.col("month"),
            pl.col("day"),
            pl.col("hour"),
        ).alias("datetime")
    ).drop(["year", "month", "day", "hour"])

    # Replace -9999 sentinel values with null, then scale
    weather_cols = [
        "air_temp", "dew_point", "sea_level_pressure", "wind_direction",
        "wind_speed", "sky_condition", "precip_1h", "precip_6h",
    ]
    for col_info in ISD_LITE_COLUMNS[4:]:
        col_name = col_info[2]
        scale = col_info[3]
        df = df.with_columns(
            pl.when(pl.col(col_name) == -9999)
            .then(None)
            .otherwise(pl.col(col_name) / scale)
            .alias(col_name)
        )

    # Interpolate short gaps (up to 3 hours)
    df = df.sort("datetime")
    for col_name in weather_cols:
        df = df.with_columns(
            pl.col(col_name).interpolate().alias(col_name)
        )

    # Filter to our date range
    df = df.filter(
        (pl.col("datetime") >= dt.datetime(data_start_year, 1, 1))
        & (pl.col("datetime") <= dt.datetime.fromisoformat(data_end + "T23:59:59"))
    )

    df = df.select(["datetime"] + weather_cols)

    df.write_parquet(output_path)
    logger.info(f"[{city}] Hourly weather: {df.height:,} rows → {output_path}")

    for col in weather_cols:
        null_pct = df[col].null_count() / df.height * 100
        if null_pct > 0:
            logger.info(f"  {col}: {null_pct:.1f}% null after interpolation")


def _parse_isd_lite_file(filepath: Path) -> list[dict]:
    """Parse a single ISD-Lite fixed-width file."""
    rows = []
    with open(filepath) as f:
        for line in f:
            row = {}
            for start, width, name, _ in ISD_LITE_COLUMNS:
                val = line[start : start + width].strip()
                try:
                    row[name] = int(val)
                except ValueError:
                    row[name] = -9999
            rows.append(row)
    return rows


def clean_ghcn_daily(city: str | None = None) -> None:
    """Parse GHCN-Daily CSV into daily weather Parquet."""
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    ghcn_station = cfg["ghcn_station"]
    data_start_year = int(cfg["data_start"][:4])
    data_end = cfg["data_end"]

    interim_dir = paths["interim_dir"]
    interim_dir.mkdir(parents=True, exist_ok=True)
    output_path = paths["weather_daily_parquet"]

    ghcn_dir = paths["raw_dir"] / "weather" / "ghcn_daily"
    csv_path = ghcn_dir / f"{ghcn_station}.csv"
    if not csv_path.exists():
        logger.error(f"[{city}] GHCN-Daily CSV not found: {csv_path}")
        logger.error("Run download-weather first.")
        return

    logger.info(f"[{city}] Parsing GHCN-Daily: {csv_path}")

    df = pl.read_csv(
        csv_path,
        has_header=False,
        new_columns=[
            "station", "date", "element", "value",
            "m_flag", "q_flag", "s_flag", "obs_time",
        ],
        schema_overrides={
            "date": pl.Utf8,
            "value": pl.Float64,
        },
    )

    df = df.with_columns(
        pl.col("date").str.to_date("%Y%m%d").alias("date")
    )

    elements = ["TMAX", "TMIN", "TAVG", "PRCP", "SNOW", "SNWD", "AWND"]
    df = df.filter(
        (pl.col("date") >= dt.date(data_start_year, 1, 1))
        & (pl.col("date") <= dt.date.fromisoformat(data_end))
        & pl.col("element").is_in(elements)
        & pl.col("q_flag").is_null()
    )

    df_wide = df.pivot(
        on="element",
        index="date",
        values="value",
        aggregate_function="first",
    ).sort("date")

    scale_map = {
        "TMAX": 10.0, "TMIN": 10.0, "TAVG": 10.0,
        "PRCP": 10.0, "SNOW": 1.0, "SNWD": 1.0, "AWND": 10.0,
    }

    for col_name, scale in scale_map.items():
        if col_name in df_wide.columns:
            df_wide = df_wide.with_columns(
                (pl.col(col_name) / scale).alias(col_name.lower())
            ).drop(col_name)

    rename_map = {
        col: col.lower()
        for col in df_wide.columns
        if col != "date" and col == col.upper()
    }
    if rename_map:
        df_wide = df_wide.rename(rename_map)

    if "tmax" in df_wide.columns and "tmin" in df_wide.columns:
        if "tavg" in df_wide.columns:
            df_wide = df_wide.with_columns(
                pl.col("tavg")
                .fill_null((pl.col("tmax") + pl.col("tmin")) / 2)
                .alias("tavg")
            )
        else:
            df_wide = df_wide.with_columns(
                ((pl.col("tmax") + pl.col("tmin")) / 2).alias("tavg")
            )
        df_wide = df_wide.with_columns(
            (pl.col("tmax") - pl.col("tmin")).alias("temp_range")
        )

    if "prcp" in df_wide.columns:
        df_wide = df_wide.with_columns(
            (pl.col("prcp") > 0.5).alias("is_rain")
        )

    if "snow" in df_wide.columns:
        df_wide = df_wide.with_columns(
            (pl.col("snow") > 0).alias("is_snow")
        )

    df_wide.write_parquet(output_path)
    logger.info(f"[{city}] Daily weather: {df_wide.height:,} rows → {output_path}")
    logger.info(f"Columns: {df_wide.columns}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean weather data")
    parser.add_argument(
        "--city", default=CITY, choices=list(CITY_CONFIGS),
        help="City to clean weather data for",
    )
    args = parser.parse_args()
    clean_isd_lite(args.city)
    clean_ghcn_daily(args.city)
