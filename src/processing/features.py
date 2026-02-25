"""
Feature engineering for forecasting models.

Builds feature matrices by merging calendar, weather, lag, rolling,
and regime features onto the time series. Outputs are model-ready
Parquet files.
"""
import datetime as dt
import math

import polars as pl

from config.logging_config import setup_logging
from config.settings import (
    COVID_LOCKDOWN_END,
    COVID_LOCKDOWN_START,
    COVID_PERIOD_END,
    COVID_PERIOD_START,
    DATA_START,
    INTERIM_DIR,
    PROCESSED_DIR,
    RAW_DIR,
)

logger = setup_logging("processing.features")


def build_daily_features() -> None:
    """Build feature matrix for daily citywide forecasting."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DIR / "features_daily_citywide.parquet"

    logger.info("Building daily citywide features...")
    ts = pl.read_parquet(PROCESSED_DIR / "ts_daily_citywide.parquet")

    # Calendar features
    ts = _add_calendar_features_daily(ts, date_col="date")

    # Holiday features
    ts = _add_holiday_features(ts, date_col="date")

    # Weather features (daily)
    weather_path = INTERIM_DIR / "weather_daily.parquet"
    if weather_path.exists():
        ts = _merge_daily_weather(ts, weather_path)
    else:
        logger.warning("Daily weather data not found, skipping weather features")

    # Lag features (shifted to prevent leakage)
    ts = _add_lag_features_daily(ts, target_col="incident_count")

    # Rolling features (shifted by 1 day)
    ts = _add_rolling_features_daily(ts, target_col="incident_count")

    # Flu ILI features
    ts = _add_flu_features_daily(ts, date_col="date")

    # Lunar features
    ts = _add_lunar_features(ts, date_col="date")

    # Daylight features
    ts = _add_daylight_features(ts, date_col="date")

    # COVID regime flags
    ts = _add_covid_flags(ts, date_col="date")

    # Trend feature
    ts = ts.with_columns(
        (
            (pl.col("date") - dt.date.fromisoformat(DATA_START)).dt.total_days()
            / 365.25
        ).alias("years_since_start")
    )

    ts.write_parquet(output_path)
    logger.info(f"Daily features: {ts.height:,} rows, {ts.width} cols → {output_path}")
    logger.info(f"Columns: {ts.columns}")


def build_hourly_features() -> None:
    """Build feature matrix for hourly by-borough forecasting."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DIR / "features_hourly_borough.parquet"

    logger.info("Building hourly by-borough features...")
    ts = pl.read_parquet(PROCESSED_DIR / "ts_hourly_borough.parquet")

    # Calendar features (including hour)
    ts = _add_calendar_features_hourly(ts, datetime_col="hour")

    # Holiday features
    ts = ts.with_columns(pl.col("hour").dt.date().alias("_date"))
    ts = _add_holiday_features(ts, date_col="_date")
    ts = ts.drop("_date")

    # Weather features (hourly)
    weather_path = INTERIM_DIR / "weather_hourly.parquet"
    if weather_path.exists():
        ts = _merge_hourly_weather(ts, weather_path)
    else:
        logger.warning("Hourly weather data not found, skipping weather features")

    # Lag features for hourly
    ts = _add_lag_features_hourly(ts, target_col="incident_count")

    # Rolling features for hourly
    ts = _add_rolling_features_hourly(ts, target_col="incident_count")

    # Flu ILI features
    ts = ts.with_columns(pl.col("hour").dt.date().alias("_date_flu"))
    ts = _add_flu_features_daily(ts, date_col="_date_flu")
    ts = ts.drop("_date_flu")

    # Lunar features
    ts = ts.with_columns(pl.col("hour").dt.date().alias("_date_lunar"))
    ts = _add_lunar_features(ts, date_col="_date_lunar")
    ts = ts.drop("_date_lunar")

    # Daylight features (with is_daylight for each hour)
    ts = ts.with_columns(pl.col("hour").dt.date().alias("_date_sun"))
    ts = _add_daylight_features(ts, date_col="_date_sun")
    ts = ts.drop("_date_sun")
    # Per-hour daylight flag: is the current hour between sunrise and sunset?
    ts = _add_is_daylight_hourly(ts, datetime_col="hour")

    # COVID flags
    ts = ts.with_columns(pl.col("hour").dt.date().alias("_date"))
    ts = _add_covid_flags(ts, date_col="_date")
    ts = ts.drop("_date")

    # Borough encoding (for global model)
    ts = ts.with_columns(pl.col("borough").cast(pl.Categorical).alias("borough_cat"))

    ts.write_parquet(output_path)
    logger.info(
        f"Hourly features: {ts.height:,} rows, {ts.width} cols → {output_path}"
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


def _add_holiday_features(df: pl.DataFrame, date_col: str) -> pl.DataFrame:
    """Merge holiday indicators."""
    holidays_path = RAW_DIR / "holidays" / "holidays.csv"
    if not holidays_path.exists():
        logger.warning("Holiday data not found, skipping holiday features")
        return df.with_columns(
            pl.lit(False).alias("is_holiday"),
            pl.lit(False).alias("is_federal_holiday"),
        )

    holidays_df = pl.read_csv(holidays_path, try_parse_dates=True)

    # One row per date: is there any holiday on this date?
    holiday_dates = (
        holidays_df.group_by("date")
        .agg(
            pl.lit(True).alias("is_holiday"),
            pl.col("is_federal").any().alias("is_federal_holiday"),
            pl.col("is_nyc_specific").any().alias("is_nyc_event"),
        )
    )

    df = df.join(holiday_dates, left_on=date_col, right_on="date", how="left")
    df = df.with_columns(
        pl.col("is_holiday").fill_null(False),
        pl.col("is_federal_holiday").fill_null(False),
        pl.col("is_nyc_event").fill_null(False),
    )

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
    """Merge hourly weather data (same weather for all boroughs)."""
    weather = pl.read_parquet(weather_path).rename({"datetime": "hour"})
    # Cast weather hour to match ts hour type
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


def _add_lag_features_hourly(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Add lag features for hourly data, per borough."""
    lags = [1, 24, 48, 168]  # 1h, 1d, 2d, 1w
    for lag in lags:
        df = df.with_columns(
            pl.col(target_col)
            .shift(lag)
            .over("borough")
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


def _add_rolling_features_hourly(df: pl.DataFrame, target_col: str) -> pl.DataFrame:
    """Add rolling statistics for hourly data, per borough."""
    windows = [24, 168]  # 1 day, 1 week in hours
    shifted = pl.col(target_col).shift(1)

    for w in windows:
        df = df.with_columns(
            shifted
            .rolling_mean(window_size=w)
            .over("borough")
            .alias(f"rolling_mean_{w}h"),
            shifted
            .rolling_std(window_size=w)
            .over("borough")
            .alias(f"rolling_std_{w}h"),
        )

    return df


# ── Flu ILI Features ─────────────────────────────────────────


def _add_flu_features_daily(df: pl.DataFrame, date_col: str) -> pl.DataFrame:
    """Merge weekly ILI rate from CDC ILINet, forward-filled to daily, lagged by 1 week."""
    flu_path = RAW_DIR / "flu" / "ili_weekly_ny.csv"
    if not flu_path.exists():
        logger.warning("Flu ILI data not found, skipping flu features")
        return df

    flu = pl.read_csv(flu_path, try_parse_dates=True)

    # Build a daily series from weekly data by forward-filling
    # week_start is the Monday of each epiweek
    flu = flu.select(
        pl.col("week_start").alias("date"),
        pl.col("ili_pct"),
        pl.col("num_ili"),
    ).sort("date")

    # Create daily date range covering the flu data
    date_min = flu["date"].min()
    date_max = flu["date"].max()
    daily_dates = pl.DataFrame({
        "date": pl.date_range(date_min, date_max, "1d", eager=True)
    })

    # Join and forward-fill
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
    logger.info(f"Flu features merged: {n_matched:,}/{df.height:,} rows matched")

    return df


# ── Lunar Features ────────────────────────────────────────────────

# Known new moon reference: 2000-01-06 18:14 UTC
_NEW_MOON_REF = dt.datetime(2000, 1, 6, 18, 14)
_SYNODIC_MONTH = 29.530588853  # days (new moon to new moon)


def _moon_phase_age(d: dt.date) -> float:
    """Return the moon's age in days (0 = new moon, ~14.76 = full moon)."""
    delta = dt.datetime.combine(d, dt.time(12, 0)) - _NEW_MOON_REF
    return delta.total_seconds() / 86400.0 % _SYNODIC_MONTH


def _add_lunar_features(df: pl.DataFrame, date_col: str) -> pl.DataFrame:
    """Add full moon binary indicator (±1 day of exact full moon)."""
    half_cycle = _SYNODIC_MONTH / 2.0  # ~14.765 days = full moon phase age

    # Compute moon age for each date using map
    dates = df[date_col].to_list()
    is_full_moon = []
    for d in dates:
        age = _moon_phase_age(d)
        # Full moon at age ~14.76 days; flag if within ±1 day
        is_full_moon.append(abs(age - half_cycle) <= 1.0)

    df = df.with_columns(
        pl.Series("is_full_moon", is_full_moon),
    )

    n_full = sum(is_full_moon)
    logger.info(
        f"Lunar features: {n_full:,} full-moon days out of {df.height:,} "
        f"({n_full / max(df.height, 1) * 100:.1f}%)"
    )
    return df


# ── Daylight Features ─────────────────────────────────────────────

# NYC Central Park coordinates
_NYC_LAT = 40.7128
_NYC_LON = -74.0060


def _solar_declination(day_of_year: int) -> float:
    """Solar declination angle in radians for a given day of the year."""
    return math.radians(23.44) * math.sin(math.radians(360 / 365.0 * (day_of_year - 81)))


def _sunrise_sunset_hour(d: dt.date) -> tuple[float, float]:
    """Return (sunrise_hour_utc, sunset_hour_utc) for NYC on a given date.

    Uses the sunrise equation with atmospheric refraction correction (-0.833°).
    Returns hours in UTC. NYC is UTC-5 (EST) / UTC-4 (EDT).
    """
    doy = d.timetuple().tm_yday
    declination = _solar_declination(doy)
    lat_rad = math.radians(_NYC_LAT)

    # Hour angle at sunrise/sunset (with refraction correction of -0.833°)
    cos_hour_angle = (
        math.sin(math.radians(-0.833)) - math.sin(lat_rad) * math.sin(declination)
    ) / (math.cos(lat_rad) * math.cos(declination))

    # Clamp for polar edge cases (shouldn't happen at NYC latitude)
    cos_hour_angle = max(-1.0, min(1.0, cos_hour_angle))
    hour_angle = math.degrees(math.acos(cos_hour_angle))

    # Equation of time correction (minutes) for more accurate solar noon
    b = math.radians(360 / 365.0 * (doy - 81))
    eot = 9.87 * math.sin(2 * b) - 7.53 * math.cos(b) - 1.5 * math.sin(b)

    # Solar noon in UTC hours (longitude correction + equation of time)
    solar_noon_utc = 12.0 - (_NYC_LON / 15.0) - (eot / 60.0)

    sunrise_utc = solar_noon_utc - hour_angle / 15.0
    sunset_utc = solar_noon_utc + hour_angle / 15.0

    return sunrise_utc, sunset_utc


def _daylight_hours(d: dt.date) -> float:
    """Compute hours of daylight for NYC on a given date."""
    sunrise, sunset = _sunrise_sunset_hour(d)
    return sunset - sunrise


def _add_daylight_features(df: pl.DataFrame, date_col: str) -> pl.DataFrame:
    """Add daylight_hours (continuous) for each date."""
    dates = df[date_col].to_list()
    hours = [_daylight_hours(d) for d in dates]

    df = df.with_columns(pl.Series("daylight_hours", hours))

    min_h, max_h = min(hours), max(hours)
    logger.info(
        f"Daylight features: range {min_h:.2f}–{max_h:.2f} hours "
        f"(shortest to longest day)"
    )
    return df


def _add_is_daylight_hourly(df: pl.DataFrame, datetime_col: str) -> pl.DataFrame:
    """Add is_daylight binary: is the hour between sunrise and sunset (local time)?"""
    dates = df[datetime_col].to_list()

    is_daylight = []
    # Cache sunrise/sunset per date to avoid recomputation
    cache: dict[dt.date, tuple[float, float]] = {}
    for timestamp in dates:
        d = timestamp.date() if hasattr(timestamp, "date") else timestamp
        if d not in cache:
            sr_utc, ss_utc = _sunrise_sunset_hour(d)
            # Convert UTC → NYC local time (approximate: EST=-5, EDT=-4)
            # Use simple DST rule: second Sunday in March to first Sunday in November
            month = d.month
            if 3 < month < 11:
                offset = -4  # EDT
            elif month == 3:
                # Second Sunday of March
                second_sun = 14 - dt.date(d.year, 3, 1).weekday()
                offset = -4 if d.day >= second_sun else -5
            elif month == 11:
                # First Sunday of November
                first_sun = 7 - dt.date(d.year, 11, 1).weekday()
                offset = -5 if d.day >= first_sun else -4
            else:
                offset = -5  # EST
            cache[d] = (sr_utc + offset, ss_utc + offset)

        sr_local, ss_local = cache[d]
        h = timestamp.hour if hasattr(timestamp, "hour") else 12
        is_daylight.append(sr_local <= h < ss_local)

    df = df.with_columns(pl.Series("is_daylight", is_daylight))
    n_light = sum(is_daylight)
    logger.info(
        f"Hourly daylight flag: {n_light:,}/{len(is_daylight):,} hours in daylight "
        f"({n_light / max(len(is_daylight), 1) * 100:.1f}%)"
    )
    return df


# ── COVID Flags ───────────────────────────────────────────────────


def _add_covid_flags(df: pl.DataFrame, date_col: str) -> pl.DataFrame:
    """Add COVID period binary indicators."""
    lockdown_start = dt.date.fromisoformat(COVID_LOCKDOWN_START)
    lockdown_end = dt.date.fromisoformat(COVID_LOCKDOWN_END)
    period_start = dt.date.fromisoformat(COVID_PERIOD_START)
    period_end = dt.date.fromisoformat(COVID_PERIOD_END)

    return df.with_columns(
        (
            (pl.col(date_col) >= lockdown_start) & (pl.col(date_col) <= lockdown_end)
        ).alias("is_covid_lockdown"),
        (
            (pl.col(date_col) >= period_start) & (pl.col(date_col) <= period_end)
        ).alias("is_covid_period"),
    )


if __name__ == "__main__":
    build_daily_features()
    build_hourly_features()
