"""
Generate holiday calendar for 2005-2025.

Includes US federal holidays, NYC-specific events, and COVID period flags.
"""
import datetime as dt

import polars as pl
import holidays as holidays_lib

from config.logging_config import setup_logging
from config.settings import (
    COVID_LOCKDOWN_END,
    COVID_LOCKDOWN_START,
    COVID_PERIOD_END,
    COVID_PERIOD_START,
    RAW_DIR,
)

logger = setup_logging("acquisition.holidays")

HOLIDAYS_CSV = RAW_DIR / "holidays" / "holidays.csv"

# NYC-specific recurring events (approximate dates)
NYC_EVENTS = {
    "NYC Marathon": lambda year: _first_sunday_in_november(year),
    "Puerto Rican Day Parade": lambda year: _second_sunday_in_june(year),
    "NYC Pride March": lambda year: _last_sunday_in_june(year),
}


def _first_sunday_in_november(year: int) -> dt.date:
    """First Sunday in November."""
    nov1 = dt.date(year, 11, 1)
    days_until_sunday = (6 - nov1.weekday()) % 7
    return nov1 + dt.timedelta(days=days_until_sunday)


def _second_sunday_in_june(year: int) -> dt.date:
    """Second Sunday in June."""
    jun1 = dt.date(year, 6, 1)
    days_until_sunday = (6 - jun1.weekday()) % 7
    first_sunday = jun1 + dt.timedelta(days=days_until_sunday)
    return first_sunday + dt.timedelta(days=7)


def _last_sunday_in_june(year: int) -> dt.date:
    """Last Sunday in June."""
    jun30 = dt.date(year, 6, 30)
    days_since_sunday = (jun30.weekday() + 1) % 7
    return jun30 - dt.timedelta(days=days_since_sunday)


def generate_holidays() -> None:
    """Generate comprehensive holiday calendar and save to CSV."""
    HOLIDAYS_CSV.parent.mkdir(parents=True, exist_ok=True)

    years = range(2005, 2026)
    rows = []

    # US Federal holidays
    us_holidays = holidays_lib.US(years=years)
    for date, name in sorted(us_holidays.items()):
        rows.append(
            {
                "date": date,
                "holiday_name": name,
                "is_federal": True,
                "is_nyc_specific": False,
            }
        )

    # NYC-specific events
    for event_name, date_fn in NYC_EVENTS.items():
        for year in years:
            try:
                event_date = date_fn(year)
                rows.append(
                    {
                        "date": event_date,
                        "holiday_name": event_name,
                        "is_federal": False,
                        "is_nyc_specific": True,
                    }
                )
            except Exception:
                logger.warning(f"Could not compute {event_name} for {year}")

    # New Year's Eve (significant for EMS — spike in calls)
    for year in years:
        rows.append(
            {
                "date": dt.date(year, 12, 31),
                "holiday_name": "New Year's Eve",
                "is_federal": False,
                "is_nyc_specific": True,
            }
        )

    # Build DataFrame
    df = pl.DataFrame(rows).sort("date")

    # Add COVID period flags as a separate convenience
    covid_lockdown_start = dt.date.fromisoformat(COVID_LOCKDOWN_START)
    covid_lockdown_end = dt.date.fromisoformat(COVID_LOCKDOWN_END)
    covid_period_start = dt.date.fromisoformat(COVID_PERIOD_START)
    covid_period_end = dt.date.fromisoformat(COVID_PERIOD_END)

    df = df.with_columns(
        (
            (pl.col("date") >= covid_lockdown_start)
            & (pl.col("date") <= covid_lockdown_end)
        ).alias("is_covid_lockdown"),
        (
            (pl.col("date") >= covid_period_start)
            & (pl.col("date") <= covid_period_end)
        ).alias("is_covid_period"),
    )

    df.write_csv(HOLIDAYS_CSV)
    logger.info(f"Generated {len(df)} holiday entries → {HOLIDAYS_CSV}")
    logger.info(f"Federal holidays: {df.filter(pl.col('is_federal')).height}")
    logger.info(f"NYC-specific events: {df.filter(pl.col('is_nyc_specific')).height}")


if __name__ == "__main__":
    generate_holidays()
