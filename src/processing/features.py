"""
Feature engineering for forecasting models.

Builds feature matrices by merging calendar, weather, lag, rolling,
and regime features onto the time series. Outputs are model-ready
Parquet files. Supports multi-city operation via city config.
"""
import argparse
import datetime as dt
import math

import polars as pl

from config.logging_config import setup_logging
from config.settings import CITY, CITY_CONFIGS, get_city_config, city_paths

logger = setup_logging("processing.features")


def build_daily_features(city: str | None = None) -> None:
    """Build feature matrix for daily citywide forecasting."""
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    processed_dir = paths["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "features_daily_citywide.parquet"

    logger.info(f"[{city}] Building daily citywide features...")
    ts = pl.read_parquet(processed_dir / "ts_daily_citywide.parquet")

    # Calendar features
    ts = _add_calendar_features_daily(ts, date_col="date")

    # Holiday features
    ts = _add_holiday_features(ts, date_col="date", city=city)

    # Weather features (daily)
    weather_path = paths["weather_daily_parquet"]
    if weather_path.exists():
        ts = _merge_daily_weather(ts, weather_path)
    else:
        logger.warning(f"[{city}] Daily weather data not found, skipping weather features")

    # Lag features (shifted to prevent leakage)
    ts = _add_lag_features_daily(ts, target_col="incident_count")

    # Rolling features (shifted by 1 day)
    ts = _add_rolling_features_daily(ts, target_col="incident_count")

    # Flu ILI features
    ts = _add_flu_features_daily(ts, date_col="date", city=city)

    # Lunar features
    ts = _add_lunar_features(ts, date_col="date")

    # Daylight features
    ts = _add_daylight_features(ts, date_col="date", city=city)

    # COVID regime flags
    ts = _add_covid_flags(ts, date_col="date", city=city)

    # Trend feature
    data_start = cfg["data_start"]
    ts = ts.with_columns(
        (
            (pl.col("date") - dt.date.fromisoformat(data_start)).dt.total_days()
            / 365.25
        ).alias("years_since_start")
    )

    ts.write_parquet(output_path)
    logger.info(f"[{city}] Daily features: {ts.height:,} rows, {ts.width} cols → {output_path}")
    logger.info(f"Columns: {ts.columns}")


def build_hourly_features(city: str | None = None) -> None:
    """Build feature matrix for hourly by-geography forecasting."""
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    processed_dir = paths["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    output_path = processed_dir / "features_hourly_geo.parquet"

    geo_col = cfg["geography_col"]
    region_col = cfg.get("geography_region_col")

    logger.info(f"[{city}] Building hourly by-{geo_col} features...")
    ts = pl.read_parquet(processed_dir / "ts_hourly_geo.parquet")

    # Calendar features (including hour)
    ts = _add_calendar_features_hourly(ts, datetime_col="hour")

    # Holiday features
    ts = ts.with_columns(pl.col("hour").dt.date().alias("_date"))
    ts = _add_holiday_features(ts, date_col="_date", city=city)
    ts = ts.drop("_date")

    # Weather features (hourly)
    weather_path = paths["weather_hourly_parquet"]
    if weather_path.exists():
        ts = _merge_hourly_weather(ts, weather_path)
    else:
        logger.warning(f"[{city}] Hourly weather data not found, skipping weather features")

    # Lag features for hourly (per geography)
    ts = _add_lag_features_hourly(ts, target_col="incident_count", geo_col=geo_col)

    # Rolling features for hourly (per geography)
    ts = _add_rolling_features_hourly(ts, target_col="incident_count", geo_col=geo_col)

    # Flu ILI features
    ts = ts.with_columns(pl.col("hour").dt.date().alias("_date_flu"))
    ts = _add_flu_features_daily(ts, date_col="_date_flu", city=city)
    ts = ts.drop("_date_flu")

    # Lunar features
    ts = ts.with_columns(pl.col("hour").dt.date().alias("_date_lunar"))
    ts = _add_lunar_features(ts, date_col="_date_lunar")
    ts = ts.drop("_date_lunar")

    # Daylight features (with is_daylight for each hour)
    ts = ts.with_columns(pl.col("hour").dt.date().alias("_date_sun"))
    ts = _add_daylight_features(ts, date_col="_date_sun", city=city)
    ts = ts.drop("_date_sun")
    ts = _add_is_daylight_hourly(ts, datetime_col="hour", city=city)

    # COVID flags
    ts = ts.with_columns(pl.col("hour").dt.date().alias("_date"))
    ts = _add_covid_flags(ts, date_col="_date", city=city)
    ts = ts.drop("_date")

    # Geography encoding (for global model)
    ts = ts.with_columns(
        pl.col(geo_col).cast(pl.Categorical).alias("geo_cat")
    )
    if region_col and region_col in ts.columns:
        ts = ts.with_columns(
            pl.col(region_col).cast(pl.Categorical).alias("region_cat")
        )

    ts.write_parquet(output_path)
    logger.info(
        f"[{city}] Hourly features: {ts.height:,} rows, {ts.width} cols → {output_path}"
    )


# ── Calendar Features ─────────────────────────────────────────────


def _add_calendar_features_daily(df: pl.DataFrame, date_col: str) -> pl.DataFrame:
    """Add calendar features for daily data."""
    return df.with_columns(
        pl.col(date_col).dt.weekday().alias("day_of_week"),  # 1=Mon .. 7=Sun
        pl.col(date_col).dt.day().alias("day_of_month"),
        pl.col(date_col).dt.month().alias("month"),
        pl.col(date_col).dt.quarter().alias("quarter"),
        pl.col(date_col).dt.year().alias("year"),
        pl.col(date_col).dt.ordinal_day().alias("day_of_year"),
        (pl.col(date_col).dt.weekday() >= 6).alias("is_weekend"),
        # Fourier terms for annual seasonality
        (
            (pl.col(date_col).dt.ordinal_day().cast(pl.Float64) / 365.25 * 2 * math.pi)
            .sin()
        ).alias("sin_annual"),
        (
            (pl.col(date_col).dt.ordinal_day().cast(pl.Float64) / 365.25 * 2 * math.pi)
            .cos()
        ).alias("cos_annual"),
        # Fourier terms for weekly seasonality
        (
            (pl.col(date_col).dt.weekday().cast(pl.Float64) / 7 * 2 * math.pi)
            .sin()
        ).alias("sin_weekly"),
        (
            (pl.col(date_col).dt.weekday().cast(pl.Float64) / 7 * 2 * math.pi)
            .cos()
        ).alias("cos_weekly"),
    )


def _add_calendar_features_hourly(
    df: pl.DataFrame, datetime_col: str
) -> pl.DataFrame:
    """Add calendar features for hourly data (includes hour-of-day)."""
    return df.with_columns(
        pl.col(datetime_col).dt.hour().alias("hour_of_day"),
        pl.col(datetime_col).dt.weekday().alias("day_of_week"),
        pl.col(datetime_col).dt.day().alias("day_of_month"),
        pl.col(datetime_col).dt.month().alias("month"),
        pl.col(datetime_col).dt.quarter().alias("quarter"),
        pl.col(datetime_col).dt.year().alias("year"),
        pl.col(datetime_col).dt.ordinal_day().alias("day_of_year"),
        (pl.col(datetime_col).dt.weekday() >= 6).alias("is_weekend"),
        # Fourier: annual
        (
            (
                pl.col(datetime_col).dt.ordinal_day().cast(pl.Float64) / 365.25
                * 2
                * math.pi
            ).sin()
        ).alias("sin_annual"),
        (
            (
                pl.col(datetime_col).dt.ordinal_day().cast(pl.Float64) / 365.25
                * 2
                * math.pi
            ).cos()
        ).alias("cos_annual"),
        # Fourier: weekly
        (
            (
                pl.col(datetime_col).dt.weekday().cast(pl.Float64) / 7 * 2 * math.pi
            ).sin()
        ).alias("sin_weekly"),
        (
            (
                pl.col(datetime_col).dt.weekday().cast(pl.Float64) / 7 * 2 * math.pi
            ).cos()
        ).alias("cos_weekly"),
        # Fourier: daily
        (
            (
                pl.col(datetime_col).dt.hour().cast(pl.Float64) / 24 * 2 * math.pi
            ).sin()
        ).alias("sin_daily"),
        (
            (
                pl.col(datetime_col).dt.hour().cast(pl.Float64) / 24 * 2 * math.pi
            ).cos()
        ).alias("cos_daily"),
    )


# ── Holiday Features ──────────────────────────────────────────────


def _add_holiday_features(
    df: pl.DataFrame, date_col: str, city: str | None = None
) -> pl.DataFrame:
    """Merge holiday indicators."""
    paths = city_paths(city)
    holidays_path = paths["holidays_csv"]
    if not holidays_path.exists():
        logger.warning(f"[{city}] Holiday data not found, skipping holiday features")
        return df.with_columns(
            pl.lit(False).alias("is_holiday"),
            pl.lit(False).alias("is_federal_holiday"),
        )

    holidays_df = pl.read_csv(holidays_path, try_parse_dates=True)

    # One row per date: is there any holiday on this date?
    agg_exprs = [
        pl.lit(True).alias("is_holiday"),
        pl.col("is_federal").any().alias("is_federal_holiday"),
    ]
    # Handle both old (is_nyc_specific) and new (is_city_event) column names
    if "is_city_event" in holidays_df.columns:
        agg_exprs.append(pl.col("is_city_event").any().alias("is_city_event"))
    elif "is_nyc_specific" in holidays_df.columns:
        agg_exprs.append(pl.col("is_nyc_specific").any().alias("is_city_event"))

    holiday_dates = holidays_df.group_by("date").agg(agg_exprs)

    df = df.join(holiday_dates, left_on=date_col, right_on="date", how="left")
    df = df.with_columns(
        pl.col("is_holiday").fill_null(False),
        pl.col("is_federal_holiday").fill_null(False),
    )
    if "is_city_event" in df.columns:
        df = df.with_columns(pl.col("is_city_event").fill_null(False))

    # Day before / after holiday
    df = df.with_columns(
        pl.col("is_holiday").shift(-1).fill_null(False).alias("is_holiday_eve"),
        pl.col("is_holiday").shift(1).fill_null(False).alias("is_day_after_holiday"),
    )

    return df


# ── Weather Features ──────────────────────────────────────────────


def _merge_daily_weather(df: pl.DataFrame, weather_path) -> pl.DataFrame:
    """Merge daily weather data."""
    weather = pl.read_parquet(weather_path)
    return df.join(weather, on="date", how="left")


def _merge_hourly_weather(df: pl.DataFrame, weather_path) -> pl.DataFrame:
    """Merge hourly weather data (same weather for all geo units)."""
    weather = pl.read_parquet(weather_path).rename({"datetime": "hour"})
    weather = weather.with_columns(pl.col("hour").dt.truncate("1h"))
    return df.join(weather, on="hour", how="left")


# ── Lag Features ──────────────────────────────────────────────────


def _add_lag_features_daily(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Add lag features for daily data (shifted to prevent leakage)."""
    lags = [1, 2, 3, 7, 14, 28, 365]
    for lag in lags:
        df = df.with_columns(
            pl.col(target_col).shift(lag).alias(f"lag_{lag}")
        )
    return df


def _add_lag_features_hourly(
    df: pl.DataFrame, target_col: str, geo_col: str = "borough"
) -> pl.DataFrame:
    """Add lag features for hourly data, per geography."""
    lags = [1, 24, 48, 168]  # 1h, 1d, 2d, 1w
    for lag in lags:
        df = df.with_columns(
            pl.col(target_col)
            .shift(lag)
            .over(geo_col)
            .alias(f"lag_{lag}")
        )
    return df


# ── Rolling Features ──────────────────────────────────────────────


def _add_rolling_features_daily(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Add rolling statistics for daily data (shifted by 1 to prevent leakage)."""
    windows = [7, 14, 30]
    shifted = pl.col(target_col).shift(1)

    for w in windows:
        df = df.with_columns(
            shifted.rolling_mean(window_size=w).alias(f"rolling_mean_{w}d"),
            shifted.rolling_std(window_size=w).alias(f"rolling_std_{w}d"),
        )

    # Expanding mean (cum_sum / cum_count)
    df = df.with_columns(
        (shifted.cum_sum() / shifted.cum_count()).alias("expanding_mean")
    )

    return df


def _add_rolling_features_hourly(
    df: pl.DataFrame, target_col: str, geo_col: str = "borough"
) -> pl.DataFrame:
    """Add rolling statistics for hourly data, per geography."""
    windows = [24, 168]  # 1 day, 1 week in hours
    shifted = pl.col(target_col).shift(1)

    for w in windows:
        df = df.with_columns(
            shifted
            .rolling_mean(window_size=w)
            .over(geo_col)
            .alias(f"rolling_mean_{w}h"),
            shifted
            .rolling_std(window_size=w)
            .over(geo_col)
            .alias(f"rolling_std_{w}h"),
        )

    return df


# ── Flu ILI Features ─────────────────────────────────────────


def _add_flu_features_daily(
    df: pl.DataFrame, date_col: str, city: str | None = None
) -> pl.DataFrame:
    """Merge weekly ILI rate from CDC ILINet, forward-filled to daily, lagged by 1 week."""
    paths = city_paths(city)
    flu_path = paths["flu_csv"]
    if not flu_path.exists():
        logger.warning(f"[{city}] Flu ILI data not found, skipping flu features")
        return df

    flu = pl.read_csv(flu_path, try_parse_dates=True)

    # Build a daily series from weekly data by forward-filling
    flu = flu.select(
        pl.col("week_start").alias("date"),
        pl.col("ili_pct"),
        pl.col("num_ili"),
    ).sort("date")

    date_min = flu["date"].min()
    date_max = flu["date"].max()
    daily_dates = pl.DataFrame({
        "date": pl.date_range(date_min, date_max, "1d", eager=True)
    })

    flu_daily = daily_dates.join(flu, on="date", how="left").with_columns(
        pl.col("ili_pct").forward_fill(),
        pl.col("num_ili").forward_fill(),
    )

    # Lag by 7 days (flu data is reported with ~1 week delay)
    flu_daily = flu_daily.with_columns(
        pl.col("ili_pct").shift(7).alias("ili_pct_lag7"),
        pl.col("num_ili").shift(7).alias("num_ili_lag7"),
    ).select("date", "ili_pct_lag7", "num_ili_lag7")

    df = df.join(flu_daily, left_on=date_col, right_on="date", how="left")
    n_matched = df.filter(pl.col("ili_pct_lag7").is_not_null()).height
    logger.info(f"[{city}] Flu features merged: {n_matched:,}/{df.height:,} rows matched")

    return df


# ── Lunar Features ────────────────────────────────────────────────

_NEW_MOON_REF = dt.datetime(2000, 1, 6, 18, 14)
_SYNODIC_MONTH = 29.530588853


def _moon_phase_age(d: dt.date) -> float:
    """Return the moon's age in days (0 = new moon, ~14.76 = full moon)."""
    delta = dt.datetime.combine(d, dt.time(12, 0)) - _NEW_MOON_REF
    return delta.total_seconds() / 86400.0 % _SYNODIC_MONTH


def _add_lunar_features(df: pl.DataFrame, date_col: str) -> pl.DataFrame:
    """Add full moon binary indicator (±1 day of exact full moon)."""
    half_cycle = _SYNODIC_MONTH / 2.0

    dates = df[date_col].to_list()
    is_full_moon = []
    for d in dates:
        age = _moon_phase_age(d)
        is_full_moon.append(abs(age - half_cycle) <= 1.0)

    df = df.with_columns(pl.Series("is_full_moon", is_full_moon))

    n_full = sum(is_full_moon)
    logger.info(
        f"Lunar features: {n_full:,} full-moon days out of {df.height:,} "
        f"({n_full / max(df.height, 1) * 100:.1f}%)"
    )
    return df


# ── Daylight Features ─────────────────────────────────────────────


def _solar_declination(day_of_year: int) -> float:
    """Solar declination angle in radians for a given day of the year."""
    return math.radians(23.44) * math.sin(math.radians(360 / 365.0 * (day_of_year - 81)))


def _sunrise_sunset_hour(d: dt.date, lat: float, lon: float) -> tuple[float, float]:
    """Return (sunrise_hour_utc, sunset_hour_utc) for a given location and date."""
    doy = d.timetuple().tm_yday
    declination = _solar_declination(doy)
    lat_rad = math.radians(lat)

    cos_hour_angle = (
        math.sin(math.radians(-0.833)) - math.sin(lat_rad) * math.sin(declination)
    ) / (math.cos(lat_rad) * math.cos(declination))

    cos_hour_angle = max(-1.0, min(1.0, cos_hour_angle))
    hour_angle = math.degrees(math.acos(cos_hour_angle))

    b = math.radians(360 / 365.0 * (doy - 81))
    eot = 9.87 * math.sin(2 * b) - 7.53 * math.cos(b) - 1.5 * math.sin(b)

    solar_noon_utc = 12.0 - (lon / 15.0) - (eot / 60.0)

    sunrise_utc = solar_noon_utc - hour_angle / 15.0
    sunset_utc = solar_noon_utc + hour_angle / 15.0

    return sunrise_utc, sunset_utc


def _daylight_hours(d: dt.date, lat: float, lon: float) -> float:
    """Compute hours of daylight for a given location on a given date."""
    sunrise, sunset = _sunrise_sunset_hour(d, lat, lon)
    return sunset - sunrise


def _add_daylight_features(
    df: pl.DataFrame, date_col: str, city: str | None = None
) -> pl.DataFrame:
    """Add daylight_hours (continuous) for each date."""
    cfg = get_city_config(city)
    lat, lon = cfg["lat"], cfg["lon"]

    dates = df[date_col].to_list()
    hours = [_daylight_hours(d, lat, lon) for d in dates]

    df = df.with_columns(pl.Series("daylight_hours", hours))

    min_h, max_h = min(hours), max(hours)
    logger.info(
        f"[{city}] Daylight features: range {min_h:.2f}–{max_h:.2f} hours"
    )
    return df


def _get_utc_offset(d: dt.date, timezone: str) -> int:
    """Get UTC offset in hours for a date in the given timezone.

    Uses simplified US DST rules (2nd Sunday March to 1st Sunday November).
    """
    month = d.month
    if timezone == "America/New_York":
        standard_offset, dst_offset = -5, -4
    elif timezone == "America/Los_Angeles":
        standard_offset, dst_offset = -8, -7
    else:
        return -5  # fallback

    if 3 < month < 11:
        return dst_offset
    elif month == 3:
        second_sun = 14 - dt.date(d.year, 3, 1).weekday()
        return dst_offset if d.day >= second_sun else standard_offset
    elif month == 11:
        first_sun = 7 - dt.date(d.year, 11, 1).weekday()
        return standard_offset if d.day >= first_sun else dst_offset
    else:
        return standard_offset


def _add_is_daylight_hourly(
    df: pl.DataFrame, datetime_col: str, city: str | None = None
) -> pl.DataFrame:
    """Add is_daylight binary: is the hour between sunrise and sunset (local time)?"""
    cfg = get_city_config(city)
    lat, lon = cfg["lat"], cfg["lon"]
    tz = cfg["timezone"]

    dates = df[datetime_col].to_list()

    is_daylight = []
    cache: dict[dt.date, tuple[float, float]] = {}
    for timestamp in dates:
        d = timestamp.date() if hasattr(timestamp, "date") else timestamp
        if d not in cache:
            sr_utc, ss_utc = _sunrise_sunset_hour(d, lat, lon)
            offset = _get_utc_offset(d, tz)
            cache[d] = (sr_utc + offset, ss_utc + offset)

        sr_local, ss_local = cache[d]
        h = timestamp.hour if hasattr(timestamp, "hour") else 12
        is_daylight.append(sr_local <= h < ss_local)

    df = df.with_columns(pl.Series("is_daylight", is_daylight))
    n_light = sum(is_daylight)
    logger.info(
        f"[{city}] Hourly daylight flag: {n_light:,}/{len(is_daylight):,} hours in daylight "
        f"({n_light / max(len(is_daylight), 1) * 100:.1f}%)"
    )
    return df


# ── COVID Flags ───────────────────────────────────────────────────


def _add_covid_flags(
    df: pl.DataFrame, date_col: str, city: str | None = None
) -> pl.DataFrame:
    """Add COVID period binary indicators."""
    cfg = get_city_config(city)
    lockdown_start = dt.date.fromisoformat(cfg["covid_lockdown"][0])
    lockdown_end = dt.date.fromisoformat(cfg["covid_lockdown"][1])
    period_start = dt.date.fromisoformat(cfg["covid_period"][0])
    period_end = dt.date.fromisoformat(cfg["covid_period"][1])

    return df.with_columns(
        (
            (pl.col(date_col) >= lockdown_start) & (pl.col(date_col) <= lockdown_end)
        ).alias("is_covid_lockdown"),
        (
            (pl.col(date_col) >= period_start) & (pl.col(date_col) <= period_end)
        ).alias("is_covid_period"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build features")
    parser.add_argument(
        "--city", default=CITY, choices=list(CITY_CONFIGS),
        help="City to build features for",
    )
    args = parser.parse_args()
    build_daily_features(args.city)
    build_hourly_features(args.city)
