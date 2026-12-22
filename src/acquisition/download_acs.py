"""
Download American Community Survey (ACS) 5-Year estimates at ZCTA level.

Uses the Census Bureau API to fetch demographic, socioeconomic, and housing
variables for all ZCTAs nationally, then filters to the cities in our study.

Requires a free Census API key: https://api.census.gov/data/key_signup.html
Set via CENSUS_API_KEY environment variable.
"""
import argparse
import json
import logging
import re
import time

import pandas as pd
import requests

from config.logging_config import setup_logging
from config.settings import (
    ACS_SUBJECT_VARIABLES,
    ACS_VARIABLES,
    CENSUS_API_KEY,
    DATA_DIR,
    ZCTA_PATTERNS,
)

logger = setup_logging("acquisition.download_acs")

ACS_YEAR = 2022
BASE_URL = f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5"
SUBJECT_URL = f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5/subject"


def _fetch_acs_table(url: str, variables: list[str], api_key: str) -> pd.DataFrame:
    """Fetch ACS variables at ZCTA level from Census API.

    Returns a DataFrame with ZCTA as index and requested variables as columns.
    """
    var_str = ",".join(["NAME"] + variables)
    params = {
        "get": var_str,
        "for": "zip code tabulation area:*",
    }
    if api_key:
        params["key"] = api_key

    logger.info(f"Fetching {len(variables)} variables from {url}...")
    response = requests.get(url, params=params, timeout=120)

    if response.status_code != 200:
        logger.error(f"Census API error {response.status_code}: {response.text[:500]}")
        raise RuntimeError(f"Census API returned {response.status_code}")

    data = response.json()
    header = data[0]
    rows = data[1:]

    df = pd.DataFrame(rows, columns=header)

    # The ZCTA column name varies; find it
    zcta_col = None
    for col in df.columns:
        if "zip code tabulation area" in col.lower():
            zcta_col = col
            break
    if zcta_col is None:
        raise RuntimeError(f"Could not find ZCTA column in API response. Columns: {list(df.columns)}")

    df = df.rename(columns={zcta_col: "zcta"})

    # Convert numeric columns and replace Census sentinel values with NaN.
    # The Census API uses negative sentinel values for missing/suppressed data:
    #   -666666666 = missing, -222222222 = too few sample, -555555555 = no sample
    CENSUS_SENTINELS = {-666666666, -666666666.0, -222222222, -555555555,
                        -333333333, -888888888}
    for col in variables:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df.loc[df[col].isin(CENSUS_SENTINELS), col] = pd.NA

    logger.info(f"Fetched {len(df):,} ZCTAs")
    return df


def download_acs() -> None:
    """Download ACS 5-Year estimates and save as parquet."""
    output_dir = DATA_DIR / "raw" / "census"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"acs_zcta_{ACS_YEAR}.parquet"

    api_key = CENSUS_API_KEY
    if not api_key:
        logger.warning(
            "CENSUS_API_KEY not set. Requests will be rate-limited. "
            "Get a free key at https://api.census.gov/data/key_signup.html"
        )

    # ── Fetch detailed tables (B-prefix) ───────────────────────────
    detail_vars = list(ACS_VARIABLES.values())
    df_detail = _fetch_acs_table(BASE_URL, detail_vars, api_key)

    # ── Fetch subject tables (S-prefix) ────────────────────────────
    time.sleep(1)  # Brief pause to be kind to the API
    subject_vars = list(ACS_SUBJECT_VARIABLES.values())
    df_subject = _fetch_acs_table(SUBJECT_URL, subject_vars, api_key)

    # ── Merge on ZCTA ──────────────────────────────────────────────
    df = df_detail.merge(df_subject[["zcta"] + subject_vars], on="zcta", how="left")

    # ── Rename columns to human-readable names ─────────────────────
    rename_map = {}
    for name, code in ACS_VARIABLES.items():
        if code in df.columns:
            rename_map[code] = name
    for name, code in ACS_SUBJECT_VARIABLES.items():
        if code in df.columns:
            rename_map[code] = name
    df = df.rename(columns=rename_map)

    # Drop NAME column if present
    df = df.drop(columns=["NAME"], errors="ignore")

    # ── Filter to study cities ─────────────────────────────────────
    city_masks = []
    for city, pattern in ZCTA_PATTERNS.items():
        mask = df["zcta"].str.match(pattern)
        n_match = mask.sum()
        city_masks.append(mask)
        logger.info(f"{city}: {n_match} ZCTAs match pattern {pattern}")

    # Keep ZCTAs that match any city
    combined_mask = city_masks[0]
    for m in city_masks[1:]:
        combined_mask = combined_mask | m
    df_filtered = df[combined_mask].copy()

    # Add city assignment column
    def _assign_city(zcta: str) -> str:
        for city, pattern in ZCTA_PATTERNS.items():
            if re.match(pattern, zcta):
                return city
        return "unknown"

    df_filtered["city"] = df_filtered["zcta"].apply(_assign_city)

    logger.info(f"\nFiltered to {len(df_filtered)} ZCTAs across study cities")
    logger.info(f"City distribution:\n{df_filtered['city'].value_counts().to_string()}")

    # ── Log data quality ───────────────────────────────────────────
    logger.info(f"\nNull counts:")
    null_counts = df_filtered.isnull().sum()
    for col, count in null_counts.items():
        if count > 0:
            logger.info(f"  {col}: {count} nulls ({count/len(df_filtered)*100:.1f}%)")

    # ── Save ───────────────────────────────────────────────────────
    df_filtered.to_parquet(output_path, index=False)
    logger.info(f"\nACS data saved to {output_path}")
    logger.info(f"Shape: {df_filtered.shape}")
    logger.info(f"Columns: {list(df_filtered.columns)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download ACS 5-Year estimates at ZCTA level"
    )
    args = parser.parse_args()
    download_acs()
