"""
Temporal train/validation/test split logic.

Split strategy:
- Train: data through Aug 2023
- Validation: Sep 2023 — Aug 2024
- Test: Sep 2024 — Aug 2025
"""
import datetime as dt

import pandas as pd
import polars as pl

from config.logging_config import setup_logging
from config.settings import TRAIN_END, VAL_END

logger = setup_logging("models.splits")

TRAIN_END_DATE = dt.date.fromisoformat(TRAIN_END)
VAL_END_DATE = dt.date.fromisoformat(VAL_END)


def split_daily(df: pl.DataFrame | pd.DataFrame) -> dict:
    """Split daily data into train/val/test by date.

    Returns dict with keys 'train', 'val', 'test', each a DataFrame.
    """
    if isinstance(df, pd.DataFrame):
        return _split_daily_pandas(df)
    return _split_daily_polars(df)


def _split_daily_polars(df: pl.DataFrame) -> dict:
    """Split Polars daily DataFrame."""
    train = df.filter(pl.col("date") <= TRAIN_END_DATE)
    val = df.filter(
        (pl.col("date") > TRAIN_END_DATE) & (pl.col("date") <= VAL_END_DATE)
    )
    test = df.filter(pl.col("date") > VAL_END_DATE)

    logger.info(
        f"Daily split — Train: {train.height:,} | "
        f"Val: {val.height:,} | Test: {test.height:,}"
    )
    return {"train": train, "val": val, "test": test}


def _split_daily_pandas(df: pd.DataFrame) -> dict:
    """Split Pandas daily DataFrame."""
    date_col = "ds" if "ds" in df.columns else "date"
    train = df[df[date_col] <= pd.Timestamp(TRAIN_END_DATE)]
    val = df[(df[date_col] > pd.Timestamp(TRAIN_END_DATE)) & (df[date_col] <= pd.Timestamp(VAL_END_DATE))]
    test = df[df[date_col] > pd.Timestamp(VAL_END_DATE)]

    logger.info(
        f"Daily split — Train: {len(train):,} | "
        f"Val: {len(val):,} | Test: {len(test):,}"
    )
    return {"train": train, "val": val, "test": test}


def split_hourly(df: pl.DataFrame | pd.DataFrame) -> dict:
    """Split hourly data into train/val/test by datetime.

    Returns dict with keys 'train', 'val', 'test'.
    """
    train_end_dt = dt.datetime.combine(TRAIN_END_DATE, dt.time(23, 59, 59))
    val_end_dt = dt.datetime.combine(VAL_END_DATE, dt.time(23, 59, 59))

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
