"""
Download weekly influenza-like illness (ILI) data from the Delphi Epidata API.

Source: CDC ILINet via CMU Delphi Epidata
- Regions: configurable per city (ny for NYC, ca for SF/LA)
- Granularity: weekly (epiweek)
- Key field: wili (weighted % ILI visits)
- Coverage: ~2010–present
"""
import argparse
import datetime as dt

import pandas as pd
import requests
from tqdm import tqdm

from config.logging_config import setup_logging
from config.settings import CITY, CITY_CONFIGS, get_city_config, city_paths

logger = setup_logging("acquisition.flu")

API_URL = "https://api.delphi.cmu.edu/epidata/fluview/"
START_YEAR = 2010
END_YEAR = 2025


def _epiweek_to_date(epiweek: int) -> dt.date:
    """Convert CDC epiweek (YYYYWW) to the Monday of that week."""
    year = epiweek // 100
    week = epiweek % 100
    jan4 = dt.date(year, 1, 4)
    week1_monday = jan4 - dt.timedelta(days=jan4.weekday())
    return week1_monday + dt.timedelta(weeks=week - 1)


def download_flu(city: str | None = None) -> None:
    """Download ILI data year by year from the Delphi Epidata API."""
    city = city or CITY
    cfg = get_city_config(city)
    paths = city_paths(city)
    region = cfg["flu_region"]
    output_csv = paths["flu_csv"]

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if output_csv.exists():
        logger.info(f"[{city}] Flu data already exists: {output_csv}")
        logger.info("Delete the file to re-download.")
        return

    logger.info(f"[{city}] Downloading ILI data for region '{region}' ({START_YEAR}–{END_YEAR})...")

    all_records = []

    for year in tqdm(range(START_YEAR, END_YEAR + 1), desc="Flu data"):
        epiweek_start = year * 100 + 1
        epiweek_end = year * 100 + 53

        resp = requests.get(
            API_URL,
            params={
                "regions": region,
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
        logger.error(f"[{city}] No flu data retrieved from API for region '{region}'.")
        return

    df = pd.DataFrame(all_records)
    df.to_csv(output_csv, index=False)

    logger.info(f"[{city}] Flu data: {len(df)} weeks → {output_csv}")
    logger.info(f"Date range: {df['week_start'].iloc[0]} — {df['week_start'].iloc[-1]}")
    logger.info(f"ILI % range: {df['ili_pct'].min():.2f} – {df['ili_pct'].max():.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download flu data")
    parser.add_argument(
        "--city", default=CITY, choices=list(CITY_CONFIGS),
        help="City to download data for",
    )
    args = parser.parse_args()
    download_flu(args.city)
