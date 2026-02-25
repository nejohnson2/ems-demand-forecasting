# NYC EMS Incident Forecasting

Forecasting system for New York City Emergency Medical Services incident volumes using 20+ years of FDNY dispatch data (~28.7M records, 2005–2025). Predicts incident demand at two granularities — **daily citywide** and **hourly by borough** — using Prophet and XGBoost, with weather and holiday data as exogenous features.

This project feeds into the [EMS dispatch simulation](EMS.md), providing realistic demand forecasts for unit allocation modeling.

## Data Sources

| Source | Description | Size |
|--------|-------------|------|
| [NYC Open Data – EMS Incident Dispatch](https://data.cityofnewyork.us/Public-Safety/EMS-Incident-Dispatch-Data/76xm-jjuj) | FDNY dispatch records (28.7M rows) | ~8.4 GB CSV |
| [NOAA ISD-Lite](https://www.ncei.noaa.gov/pub/data/noaa/isd-lite/) | Hourly weather — Central Park station (725053-94728) | ~4 MB |
| [NOAA GHCN-Daily](https://www.ncei.noaa.gov/pub/data/ghcn/daily/) | Daily weather — station USW00094728 | ~15 MB |
| `holidays` Python package | US federal holidays + NYC-specific events | Generated |

## Models

- **Prophet** — Time series model with yearly/weekly/monthly seasonality, holiday regressors, weather covariates, and COVID-era changepoint detection
- **XGBoost** — Gradient-boosted trees with full feature engineering (calendar, weather, lags, rolling stats, COVID flags), Optuna hyperparameter optimization (100 trials), and SHAP interpretability
- **Naive baselines** — Seasonal naive (same day/hour last week) and historical mean for comparison

### Temporal Split

| Set | Date Range | Purpose |
|-----|-----------|---------|
| Train | 2005-01-01 – 2023-08-31 | Model fitting |
| Validation | 2023-09-01 – 2024-08-31 | Hyperparameter tuning |
| Test | 2024-09-01 – 2025-08-31 | Final evaluation |

Hourly-by-borough models use data from 2015 onward (borough field is null in earlier records).

## Project Structure

```
ems-simulation/
├── config/
│   ├── settings.py              # Paths, URLs, constants, date ranges, seeds
│   └── logging_config.py        # Shared logging setup
├── data/
│   ├── raw/                     # Downloaded CSVs (EMS, weather, holidays)
│   ├── interim/                 # Cleaned Parquet files
│   ├── processed/               # Feature-engineered, model-ready Parquet
│   └── sample/                  # Subset for dev mode (2023+)
├── src/
│   ├── acquisition/             # Data download scripts
│   │   ├── download_ems.py      # Bulk CSV streaming download
│   │   ├── download_weather.py  # NOAA ISD-Lite + GHCN-Daily
│   │   └── generate_holidays.py # Federal + NYC holidays with COVID flags
│   ├── processing/              # Data cleaning and feature engineering
│   │   ├── clean_ems.py         # Polars lazy: type-cast, validate → Parquet
│   │   ├── clean_weather.py     # Parse ISD-Lite/GHCN, interpolate gaps
│   │   ├── aggregate.py         # Hourly-by-borough + daily-citywide counts
│   │   ├── features.py          # Calendar, weather, lag, rolling, COVID flags
│   │   └── create_sample.py     # Last 2 years for dev mode
│   ├── analysis/
│   │   └── eda.py               # Statistics → results/eda/ (no plots)
│   ├── models/
│   │   ├── splits.py            # Temporal train/val/test split logic
│   │   ├── prophet_model.py     # Daily + hourly Prophet
│   │   ├── xgboost_model.py     # XGBoost + Optuna + SHAP
│   │   └── evaluate.py          # MAE, RMSE, MAPE, MASE, R²
│   └── visualization/           # Reads saved results, generates figures
│       ├── style.py             # Publication theme (300 DPI, serif, palettes)
│       ├── plot_eda.py          # 10 EDA figures
│       ├── plot_models.py       # Forecasts, components, importance, SHAP
│       └── plot_evaluation.py   # Model comparison charts
├── results/
│   ├── eda/                     # EDA tables and statistics
│   ├── models/                  # Predictions, model artifacts, SHAP values
│   ├── evaluation/              # Comparison metrics
│   └── figures/                 # PNG + PDF figures
├── Makefile                     # Pipeline orchestration
├── requirements.txt             # Python dependencies
└── README.md
```

## Setup

Requires **Python 3.12+**.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Full Pipeline

Run everything end-to-end (download → process → EDA → models → evaluate → visualize):

```bash
make all
```

The EMS data download is ~8.4 GB and takes a while. Subsequent stages use Parquet for faster I/O.

### Individual Stages

```bash
make download      # Download EMS, weather, and holiday data
make process       # Clean, aggregate, and engineer features
make eda           # Run exploratory data analysis
make models        # Train Prophet and XGBoost (daily + hourly)
make evaluate      # Compute metrics and compare against baselines
make visualize     # Generate all publication-quality figures
```

### Development Mode

Run the full pipeline on a 2-year sample for fast iteration:

```bash
make dev
```

### Clean Up

```bash
make clean         # Remove all interim, processed, and results data
make clean-models  # Remove only model outputs and evaluation results
```

## Key Design Decisions

- **Polars** for all data processing (handles 28.7M rows efficiently via lazy evaluation and streaming); Pandas only at the Prophet/XGBoost interface
- **Parquet** as interchange format between pipeline stages (8.4 GB CSV → ~1.5 GB Parquet)
- **Visualization separated from analysis** — analysis scripts save results to files, visualization scripts read those files and generate figures. This allows regenerating figures without re-running models
- **XGBoost hourly strategy** — single global model with borough as a categorical feature (more data-efficient than per-borough models)
- **Lag features shifted by 1** to prevent data leakage in rolling statistics

## Evaluation Metrics

All models are evaluated on the held-out test set (Sep 2024 – Aug 2025) using:

| Metric | Description |
|--------|-------------|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| MAPE | Mean Absolute Percentage Error |
| MASE | Mean Absolute Scaled Error (vs. naive baseline) |
| R² | Coefficient of determination |

## Dependencies

Core libraries: polars, pandas, pyarrow, prophet, xgboost, scikit-learn, optuna, shap, holidays, matplotlib, seaborn, statsmodels, scipy. See [requirements.txt](requirements.txt) for full list.
