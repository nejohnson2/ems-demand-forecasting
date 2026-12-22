"""
Central configuration for the EMS Incident Forecasting project.
All paths, constants, seeds, and parameters in one place.

Supports multi-city operation (NYC, SF, Seattle) via CITY_CONFIGS and
a CITY environment variable (default: "nyc").
"""
from pathlib import Path
import os

# ── Active City ───────────────────────────────────────────────────
CITY = os.environ.get("CITY", "nyc")

# ── Paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

# Data mode: "full" or "sample"
DATA_MODE = os.environ.get("DATA_MODE", "full")

# ── Reproducibility ───────────────────────────────────────────────
RANDOM_SEED = 42

# ── ISD-Lite URL template (shared across cities) ─────────────────
ISD_LITE_URL_TEMPLATE = (
    "https://www.ncei.noaa.gov/pub/data/noaa/isd-lite/{year}/{station}-{year}.gz"
)

# ── Multi-City Configuration ──────────────────────────────────────
CITY_CONFIGS = {
    "nyc": {
        "name": "New York City",
        # EMS data source
        "ems_url": (
            "https://data.cityofnewyork.us/api/views/76xm-jjuj/rows.csv"
            "?accessType=DOWNLOAD"
        ),
        "ems_raw_filename": "ems_incident_dispatch.csv",
        "ems_cleaned_filename": "ems_cleaned.parquet",
        # Date ranges
        "data_start": "2005-01-01",
        "data_end": "2025-08-31",
        "hourly_start": "2015-01-01",  # borough/dispatch_area null before this
        # Train/val/test split
        "train_end": "2023-08-31",
        "val_end": "2024-08-31",
        # Geography
        "geography_col": "dispatch_area",       # hourly model predicts at this level
        "geography_region_col": "borough",       # coarse region as categorical feature
        "geographies": None,                     # discovered from data (31 dispatch areas)
        "regions": [
            "MANHATTAN", "BRONX", "BROOKLYN", "QUEENS",
            "RICHMOND / STATEN ISLAND",
        ],
        # Weather stations
        "isd_station": "725053-94728",           # Central Park ISD
        "ghcn_station": "USW00094728",           # Central Park GHCN
        # Flu
        "flu_region": "ny",                      # HHS Region 2
        # Location (for daylight/solar calculations)
        "lat": 40.7128,
        "lon": -74.0060,
        "timezone": "America/New_York",
        # COVID
        "covid_lockdown": ("2020-03-15", "2020-06-15"),
        "covid_period": ("2020-03-01", "2022-06-30"),
        # City-specific events (EMS-relevant)
        "city_events": {
            "NYC Marathon": "first_sunday_november",
            "Puerto Rican Day Parade": "second_sunday_june",
            "NYC Pride March": "last_sunday_june",
            "New Year's Eve": "dec_31",
        },
    },
    "sf": {
        "name": "San Francisco",
        # EMS data source
        "ems_url": (
            "https://data.sfgov.org/api/views/nuek-vuh3/rows.csv"
            "?accessType=DOWNLOAD"
        ),
        "ems_raw_filename": "sf_fire_calls.csv",
        "ems_cleaned_filename": "sf_ems_cleaned.parquet",
        # Date ranges
        "data_start": "2003-01-01",
        "data_end": "2025-08-31",
        "hourly_start": "2003-01-01",  # geography available from start
        # Train/val/test split
        "train_end": "2023-08-31",
        "val_end": "2024-08-31",
        # Geography
        "geography_col": "station_area",         # fire station districts
        "geography_region_col": "battalion",      # coarse region as feature
        "geographies": None,                      # discovered from data
        "regions": None,                          # discovered from data
        # Weather stations
        "isd_station": "724940-23234",           # SFO
        "ghcn_station": "USW00023234",           # SFO GHCN
        # Flu
        "flu_region": "ca",                      # HHS Region 9
        # Location
        "lat": 37.7749,
        "lon": -122.4194,
        "timezone": "America/Los_Angeles",
        # COVID
        "covid_lockdown": ("2020-03-16", "2020-06-15"),
        "covid_period": ("2020-03-01", "2022-06-30"),
        # City-specific events
        "city_events": {
            "Bay to Breakers": "third_sunday_may",
            "SF Pride": "last_sunday_june",
            "Fleet Week": "second_saturday_october",
            "New Year's Eve": "dec_31",
        },
    },
    "seattle": {
        "name": "Seattle",
        # EMS data source (Real Time Fire 911 Calls)
        "ems_url": (
            "https://data.seattle.gov/api/views/kzjm-xkqj/rows.csv"
            "?accessType=DOWNLOAD"
        ),
        "ems_raw_filename": "seattle_fire_911.csv",
        "ems_cleaned_filename": "seattle_ems_cleaned.parquet",
        # Date ranges
        "data_start": "2003-11-01",
        "data_end": "2025-08-31",
        "hourly_start": "2003-11-01",
        # Train/val/test split
        "train_end": "2023-08-31",
        "val_end": "2024-08-31",
        # Geography
        "geography_col": "station",              # derived from data (placeholder)
        "geography_region_col": None,             # no coarse region grouping
        "geographies": None,                      # discovered from data
        "regions": None,
        # Weather stations
        "isd_station": "727930-24233",            # Seattle-Tacoma airport (SEA)
        "ghcn_station": "USW00024233",            # SeaTac GHCN
        # Flu
        "flu_region": "wa",                       # HHS Region 10
        # Location
        "lat": 47.6062,
        "lon": -122.3321,
        "timezone": "America/Los_Angeles",
        # COVID
        "covid_lockdown": ("2020-03-23", "2020-06-15"),
        "covid_period": ("2020-03-01", "2022-06-30"),
        # City-specific events
        "city_events": {
            "Seafair": "first_saturday_august",
            "New Year's Eve": "dec_31",
        },
    },
}


def get_city_config(city: str | None = None) -> dict:
    """Return config dict for the given city (default: CITY env var)."""
    city = city or CITY
    if city not in CITY_CONFIGS:
        raise ValueError(f"Unknown city: {city!r}. Choose from: {list(CITY_CONFIGS)}")
    return CITY_CONFIGS[city]


# ── Derived paths for active city ─────────────────────────────────
def city_paths(city: str | None = None) -> dict:
    """Return all data paths for a given city."""
    cfg = get_city_config(city)
    city_key = city or CITY
    return {
        "raw_dir": DATA_DIR / "raw" / city_key,
        "interim_dir": DATA_DIR / "interim" / city_key,
        "processed_dir": DATA_DIR / "processed" / city_key,
        "sample_dir": DATA_DIR / "sample" / city_key,
        "results_dir": RESULTS_DIR / city_key,
        "ems_raw_csv": DATA_DIR / "raw" / city_key / "ems" / cfg["ems_raw_filename"],
        "ems_cleaned_parquet": DATA_DIR / "interim" / city_key / cfg["ems_cleaned_filename"],
        "weather_hourly_parquet": DATA_DIR / "interim" / city_key / "weather_hourly.parquet",
        "weather_daily_parquet": DATA_DIR / "interim" / city_key / "weather_daily.parquet",
        "holidays_csv": DATA_DIR / "raw" / city_key / "holidays" / "holidays.csv",
        "flu_csv": DATA_DIR / "raw" / city_key / "flu" / f"ili_weekly_{cfg['flu_region']}.csv",
    }


# ── Backward-compatible aliases (NYC defaults) ────────────────────
# These keep existing single-city code working until fully migrated.
_nyc = get_city_config("nyc")
_nyc_paths = city_paths("nyc")

RAW_DIR = DATA_DIR / "raw" / "nyc"
INTERIM_DIR = DATA_DIR / "interim" / "nyc"
PROCESSED_DIR = DATA_DIR / "processed" / "nyc"
SAMPLE_DIR = DATA_DIR / "sample" / "nyc"

EMS_BULK_URL = _nyc["ems_url"]
EMS_SODA_ENDPOINT = "https://data.cityofnewyork.us/resource/76xm-jjuj.json"
EMS_RAW_CSV = _nyc_paths["ems_raw_csv"]
EMS_CLEANED_PARQUET = _nyc_paths["ems_cleaned_parquet"]

ISD_STATION = _nyc["isd_station"]
GHCN_STATION = _nyc["ghcn_station"]
GHCN_URL = (
    f"https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/{GHCN_STATION}.csv.gz"
)

BOROUGHS = _nyc["regions"]

DATA_START = _nyc["data_start"]
DATA_END = _nyc["data_end"]
TRAIN_END = _nyc["train_end"]
VAL_END = _nyc["val_end"]
HOURLY_BOROUGH_START = _nyc["hourly_start"]

COVID_LOCKDOWN_START = _nyc["covid_lockdown"][0]
COVID_LOCKDOWN_END = _nyc["covid_lockdown"][1]
COVID_PERIOD_START = _nyc["covid_period"][0]
COVID_PERIOD_END = _nyc["covid_period"][1]

# ── Model Hyperparameters (defaults) ─────────────────────────────
XGBOOST_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": ["rmse", "mae"],
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "seed": RANDOM_SEED,
    "tree_method": "hist",
}

OPTUNA_N_TRIALS = 100
XGBOOST_NUM_BOOST_ROUND = 2000
XGBOOST_EARLY_STOPPING_ROUNDS = 50

# ── Census / ACS Configuration ───────────────────────────────────
CENSUS_API_KEY = os.environ.get("CENSUS_API_KEY", "")

# ZCTA filter patterns per city (for filtering national ACS data)
ZCTA_PATTERNS = {
    "nyc": r"^1[01]\d{3}$",      # 10xxx-11xxx
    "sf": r"^941\d{2}$",          # 941xx
    "seattle": r"^981\d{2}$",     # 981xx
}

# ACS 5-Year variables to download (2022 vintage, 2018-2022)
ACS_VARIABLES = {
    # Detailed tables (B-prefix) — base endpoint
    "total_population": "B01003_001E",
    "median_age": "B01002_001E",
    "white_nh": "B03002_003E",
    "black_nh": "B03002_004E",
    "hispanic": "B03002_012E",
    "race_total": "B03002_001E",
    "median_household_income": "B19013_001E",
    "tenure_total": "B25003_001E",
    "renter_occupied": "B25003_003E",
    "median_gross_rent": "B25064_001E",
    "housing_units": "B25024_001E",
}

# Subject tables (S-prefix) — subject endpoint
ACS_SUBJECT_VARIABLES = {
    "pct_65_plus": "S0101_C02_030E",
    "poverty_rate": "S1701_C03_001E",
    "pct_uninsured": "S2701_C05_001E",
    "unemployment_rate": "S2301_C04_001E",
}
