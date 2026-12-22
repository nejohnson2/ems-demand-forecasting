"""
Generate holiday calendar for any configured city.

Includes US federal holidays, city-specific events, and COVID period flags.
"""
import argparse
import datetime as dt

import polars as pl
import holidays as holidays_lib

from config.logging_config import setup_logging
from config.settings import CITY, CITY_CONFIGS, get_city_config, city_paths

logger = setup_logging("acquisition.holidays")


# ── Date calculation helpers ──────────────────────────────────────

def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> dt.date:
    """Return the nth occurrence of weekday (0=Mon, 6=Sun) in month."""
    first = dt.date(year, month, 1)
    days_ahead = (weekday - first.weekday()) % 7
    first_occ = first + dt.timedelta(days=days_ahead)
    return first_occ + dt.timedelta(weeks=n - 1)


def _last_weekday_of_month(year: int, month: int, weekday: int) -> dt.date:
    """Return the last occurrence of weekday in month."""
    # Start from end of month
    if month == 12:
        last_day = dt.date(year, 12, 31)
    else:
        last_day = dt.date(year, month + 1, 1) - dt.timedelta(days=1)
    days_back = (last_day.weekday() - weekday) % 7
    return last_day - dt.timedelta(days=days_back)


# Mapping from event rule strings to date functions
EVENT_RULES = {
    "first_sunday_november": lambda y: _nth_weekday_of_month(y, 11, 6, 1),
    "second_sunday_june": lambda y: _nth_weekday_of_month(y, 6, 6, 2),
    "last_sunday_june": lambda y: _last_weekday_of_month(y, 6, 6),
    "third_sunday_may": lambda y: _nth_weekday_of_month(y, 5, 6, 3),
    "second_saturday_october": lambda y: _nth_weekday_of_month(y, 10, 5, 2),
    "dec_31": lambda y: dt.date(y, 12, 31),
    "jan_1": lambda y: dt.date(y, 1, 1),
}


def generate_holidays(city: str | None = None) -> None:
    """Generate comprehensive holiday calendar and save to CSV."""
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    holidays_csv = paths["holidays_csv"]
    holidays_csv.parent.mkdir(parents=True, exist_ok=True)

    start_year = int(cfg["data_start"][:4])
    end_year = int(cfg["data_end"][:4])
    years = range(start_year, end_year + 1)

    rows = []

    # US Federal holidays
    us_holidays = holidays_lib.US(years=years)
    for date, name in sorted(us_holidays.items()):
        rows.append({
            "date": date,
            "holiday_name": name,
            "is_federal": True,
            "is_city_event": False,
        })

    # City-specific events
    city_events = cfg.get("city_events", {})
    for event_name, rule_key in city_events.items():
        date_fn = EVENT_RULES.get(rule_key)
        if date_fn is None:
            logger.warning(f"Unknown event rule: {rule_key} for {event_name}")
            continue
        for year in years:
            try:
                event_date = date_fn(year)
                rows.append({
                    "date": event_date,
                    "holiday_name": event_name,
                    "is_federal": False,
                    "is_city_event": True,
                })
            except Exception:
                logger.warning(f"Could not compute {event_name} for {year}")

    # Build DataFrame
    df = pl.DataFrame(rows).sort("date")

    # Add COVID period flags
    covid_lockdown_start = dt.date.fromisoformat(cfg["covid_lockdown"][0])
    covid_lockdown_end = dt.date.fromisoformat(cfg["covid_lockdown"][1])
    covid_period_start = dt.date.fromisoformat(cfg["covid_period"][0])
    covid_period_end = dt.date.fromisoformat(cfg["covid_period"][1])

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

    df.write_csv(holidays_csv)
    logger.info(f"[{city}] Generated {len(df)} holiday entries → {holidays_csv}")
    logger.info(f"Federal holidays: {df.filter(pl.col('is_federal')).height}")
    logger.info(f"City events: {df.filter(pl.col('is_city_event')).height}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate holidays")
    parser.add_argument(
        "--city", default=CITY, choices=list(CITY_CONFIGS),
        help="City to generate holidays for",
    )
    args = parser.parse_args()
    generate_holidays(args.city)
