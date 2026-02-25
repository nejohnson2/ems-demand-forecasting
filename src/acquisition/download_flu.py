"""
Download weekly influenza-like illness (ILI) data from the Delphi Epidata API.

Source: CDC ILINet via CMU Delphi Epidata
- Region: New York state
- Granularity: weekly (epiweek)
- Key field: wili (weighted % ILI visits)
- Coverage: ~2010–present
"""
import datetime as dt
import json
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from config.logging_config import setup_logging
from config.settings import RAW_DIR

logger = setup_logging("acquisition.flu")

FLU_DIR = RAW_DIR / "flu"
OUTPUT_CSV = FLU_DIR / "ili_weekly_ny.csv"

API_URL = "https://api.delphi.cmu.edu/epidata/fluview/"
REGION = "ny"
START_YEAR = 2010
END_YEAR = 2025


def _epiweek_to_date(epiweek: int) -> dt.date:
    """Convert CDC epiweek (YYYYWW) to the Monday of that week."""
    year = epiweek // 100
    week = epiweek % 100
    # ISO week: Jan 4 is always in week 1
    jan4 = dt.date(year, 1, 4)
    # Monday of week 1
    week1_monday = jan4 - dt.timedelta(days=jan4.weekday())
    return week1_monday + dt.timedelta(weeks=week - 1)


def download_flu() -> None:
    """Download ILI data year by year from the Delphi Epidata API."""
    FLU_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_CSV.exists():
        logger.info(f"Flu data already exists: {OUTPUT_CSV}")
        logger.info("Delete the file to re-download.")
        return

    logger.info(f"Downloading ILI data for {REGION} ({START_YEAR}–{END_YEAR})...")

    all_records = []

    for year in tqdm(range(START_YEAR, END_YEAR + 1), desc="Flu data"):
        epiweek_start = year * 100 + 1
        epiweek_end = year * 100 + 53

        resp = requests.get(
            API_URL,
            params={
                "regions": REGION,
                "epiweeks": f"{epiweek_start}-{epiweek_end}",
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()

        if data.get("result", -1) == 1 and data.get("epidata"):
            for rec in data["epidata"]:
                all_records.append({
                    "epiweek": rec["epiweek"],
                    "week_start": _epiweek_to_date(rec["epiweek"]).isoformat(),
                    "ili_pct": rec["ili"],
                    "wili_pct": rec["wili"],
                    "num_ili": rec["num_ili"],
                    "num_patients": rec["num_patients"],
                    "num_providers": rec["num_providers"],
                })

    if not all_records:
        logger.error("No flu data retrieved from API.")
        return

    df = pd.DataFrame(all_records)
    df.to_csv(OUTPUT_CSV, index=False)

    logger.info(f"Flu data: {len(df)} weeks → {OUTPUT_CSV}")
    logger.info(f"Date range: {df['week_start'].iloc[0]} — {df['week_start'].iloc[-1]}")
    logger.info(f"ILI % range: {df['ili_pct'].min():.2f} – {df['ili_pct'].max():.2f}")


if __name__ == "__main__":
    download_flu()
