"""
Central configuration for the EMS Incident Forecasting project.
All paths, constants, seeds, and parameters in one place.
"""
from pathlib import Path
import os

# ── Paths ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"
RESULTS_DIR = PROJECT_ROOT / "results"

# Data mode: "full" or "sample"
DATA_MODE = os.environ.get("DATA_MODE", "full")

# ── Reproducibility ───────────────────────────────────────────────
RANDOM_SEED = 42

# ── EMS Data Source ───────────────────────────────────────────────
EMS_BULK_URL = (
    "https://data.cityofnewyork.us/api/views/76xm-jjuj/rows.csv"
    "?accessType=DOWNLOAD"
)
EMS_SODA_ENDPOINT = "https://data.cityofnewyork.us/resource/76xm-jjuj.json"
EMS_RAW_CSV = RAW_DIR / "ems" / "ems_incident_dispatch.csv"
EMS_CLEANED_PARQUET = INTERIM_DIR / "ems_cleaned.parquet"

# ── NOAA Weather Stations ─────────────────────────────────────────
# Central Park, NYC
ISD_STATION = "725053-94728"
ISD_LITE_URL_TEMPLATE = (
    "https://www.ncei.noaa.gov/pub/data/noaa/isd-lite/{year}/{station}-{year}.gz"
)

GHCN_STATION = "USW00094728"
GHCN_URL = (
    f"https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/{GHCN_STATION}.csv.gz"
)

# ── Boroughs ──────────────────────────────────────────────────────
BOROUGHS = [
    "MANHATTAN",
    "BRONX",
    "BROOKLYN",
    "QUEENS",
    "RICHMOND / STATEN ISLAND",
]

# ── Date Ranges ───────────────────────────────────────────────────
DATA_START = "2005-01-01"
DATA_END = "2025-08-31"

# Train/val/test temporal split
TRAIN_END = "2023-08-31"
VAL_END = "2024-08-31"
# Test: everything after VAL_END through DATA_END

# Hourly-by-borough models only use data from this date forward
# (borough field is null in earlier records)
HOURLY_BOROUGH_START = "2015-01-01"

# ── COVID Period ──────────────────────────────────────────────────
COVID_LOCKDOWN_START = "2020-03-15"
COVID_LOCKDOWN_END = "2020-06-15"
COVID_PERIOD_START = "2020-03-01"
COVID_PERIOD_END = "2022-06-30"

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

PROPHET_CHANGEPOINT_PRIOR_SCALE = 0.05
PROPHET_SEASONALITY_MODE = "multiplicative"

# ── LSTM Hyperparameters ─────────────────────────────────────────
LSTM_HIDDEN_SIZE = 128
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.2
LSTM_SEQ_LEN_DAILY = 30
LSTM_SEQ_LEN_HOURLY = 168
LSTM_BATCH_SIZE_DAILY = 64
LSTM_BATCH_SIZE_HOURLY = 256
LSTM_MAX_EPOCHS_DAILY = 200
LSTM_MAX_EPOCHS_HOURLY = 100
LSTM_LR = 1e-3
LSTM_PATIENCE = 15

# ── TFT Hyperparameters ─────────────────────────────────────────
TFT_MAX_ENCODER_DAILY = 30
TFT_MAX_ENCODER_HOURLY = 168
TFT_BATCH_SIZE_DAILY = 64
TFT_BATCH_SIZE_HOURLY = 128
TFT_MAX_EPOCHS_DAILY = 100
TFT_MAX_EPOCHS_HOURLY = 50
TFT_PATIENCE = 10
