"""
Temporal train/validation/test split logic.

Split boundaries are derived from the active city's config.
Default (NYC):
- Train: data through Aug 2023
- Validation: Sep 2023 — Aug 2024
- Test: Sep 2024 — Aug 2025
"""
import datetime as dt

import pandas as pd
import polars as pl

from config.logging_config import setup_logging
from config.settings import CITY, get_city_config

logger = setup_logging("models.splits")


def _get_split_dates(city: str | None = None) -> tuple[dt.date, dt.date]:
    """Return (train_end_date, val_end_date) for the given city."""
    cfg = get_city_config(city or CITY)
    return (
        dt.date.fromisoformat(cfg["train_end"]),
        dt.date.fromisoformat(cfg["val_end"]),
    )


def split_daily(df: pl.DataFrame | pd.DataFrame, city: str | None = None) -> dict:
    """Split daily data into train/val/test by date.

    Returns dict with keys 'train', 'val', 'test', each a DataFrame.
    """
    train_end, val_end = _get_split_dates(city)

    if isinstance(df, pd.DataFrame):
        return _split_daily_pandas(df, train_end, val_end)
    return _split_daily_polars(df, train_end, val_end)


def _split_daily_polars(
    df: pl.DataFrame, train_end: dt.date, val_end: dt.date
) -> dict:
    """Split Polars daily DataFrame."""
    train = df.filter(pl.col("date") <= train_end)
    val = df.filter(
        (pl.col("date") > train_end) & (pl.col("date") <= val_end)
    )
    test = df.filter(pl.col("date") > val_end)

    logger.info(
        f"Daily split — Train: {train.height:,} | "
        f"Val: {val.height:,} | Test: {test.height:,}"
    )
    return {"train": train, "val": val, "test": test}


def _split_daily_pandas(
    df: pd.DataFrame, train_end: dt.date, val_end: dt.date
) -> dict:
    """Split Pandas daily DataFrame."""
    date_col = "ds" if "ds" in df.columns else "date"
    train_end_ts = pd.Timestamp(train_end)
    val_end_ts = pd.Timestamp(val_end)

    train = df[df[date_col] <= train_end_ts]
    val = df[(df[date_col] > train_end_ts) & (df[date_col] <= val_end_ts)]
    test = df[df[date_col] > val_end_ts]

    logger.info(
        f"Daily split — Train: {len(train):,} | "
        f"Val: {len(val):,} | Test: {len(test):,}"
    )
    return {"train": train, "val": val, "test": test}


def split_hourly(df: pl.DataFrame | pd.DataFrame, city: str | None = None) -> dict:
    """Split hourly data into train/val/test by datetime.

    Returns dict with keys 'train', 'val', 'test'.
    """
    train_end, val_end = _get_split_dates(city)
    train_end_dt = dt.datetime.combine(train_end, dt.time(23, 59, 59))
    val_end_dt = dt.datetime.combine(val_end, dt.time(23, 59, 59))

    if isinstance(df, pd.DataFrame):
        dt_col = "ds" if "ds" in df.columns else "hour"
        train = df[df[dt_col] <= train_end_dt]
        val = df[(df[dt_col] > train_end_dt) & (df[dt_col] <= val_end_dt)]
        test = df[df[dt_col] > val_end_dt]
    else:
        dt_col = "ds" if "ds" in df.columns else "hour"
        train = df.filter(pl.col(dt_col) <= train_end_dt)
        val = df.filter(
            (pl.col(dt_col) > train_end_dt) & (pl.col(dt_col) <= val_end_dt)
        )
        test = df.filter(pl.col(dt_col) > val_end_dt)

    n = lambda x: len(x) if isinstance(x, pd.DataFrame) else x.height
    logger.info(
        f"Hourly split — Train: {n(train):,} | "
        f"Val: {n(val):,} | Test: {n(test):,}"
    )
    return {"train": train, "val": val, "test": test}
