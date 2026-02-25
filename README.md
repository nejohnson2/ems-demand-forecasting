# NYC EMS Incident Forecasting

Forecasting system for New York City Emergency Medical Services incident volumes using 20+ years of FDNY dispatch data (~28.7M records, 2005–2025). Predicts incident demand at two granularities — **daily citywide** and **hourly by borough** — using statistical, machine learning, and deep learning models with weather, holiday, and epidemiological data as exogenous features.

This project feeds into the [EMS dispatch simulation](EMS.md), providing realistic demand forecasts for unit allocation modeling.

## Data Sources

| Source | Description | Size |
|--------|-------------|------|
| [NYC Open Data – EMS Incident Dispatch](https://data.cityofnewyork.us/Public-Safety/EMS-Incident-Dispatch-Data/76xm-jjuj) | FDNY dispatch records (28.7M rows) | ~8.4 GB CSV |
| [NOAA ISD-Lite](https://www.ncei.noaa.gov/pub/data/noaa/isd-lite/) | Hourly weather — Central Park station (725053-94728) | ~4 MB |
| [NOAA GHCN-Daily](https://www.ncei.noaa.gov/pub/data/ghcn/daily/) | Daily weather — station USW00094728 | ~15 MB |
| [CDC ILINet](https://www.cdc.gov/flu/weekly/) | Weekly influenza-like illness (ILI) rates — HHS Region 2 | ~1 MB |
| `holidays` Python package | US federal holidays + NYC-specific events | Generated |

## Models

### Statistical / Explanatory
- **OLS Regression** — Full statistical inference (coefficients, p-values, confidence intervals, VIF) on standardized features via statsmodels
- **Lasso** — L1-regularized regression with cross-validated alpha for automated feature selection (sklearn LassoCV)
- **Prophet** — Additive time series model with yearly/weekly/monthly seasonality, holiday regressors, weather covariates, and COVID-era changepoint detection

### Machine Learning
- **XGBoost** — Gradient-boosted trees with full feature engineering (calendar, weather, lags, rolling stats, ILI rates, COVID flags), Optuna hyperparameter optimization (100 trials), and SHAP interpretability

### Deep Learning
- **LSTM** — 2-layer LSTM (hidden=128) with self-attention, sequence-to-one prediction (30-day / 168-hour lookback), trained on MPS/CUDA with early stopping
- **Temporal Fusion Transformer (TFT)** — State-of-the-art architecture with variable selection, temporal attention, and built-in interpretability via pytorch-forecasting + Lightning

### Baselines
- **Naive Seasonal** — Same day/hour last week
- **Historical Mean** — Global average

## Results

All models evaluated on the held-out test set (Sep 2024 – Aug 2025).

### Daily Citywide

| Model | MAE | RMSE | MAPE | MASE | R² |
|-------|-----|------|------|------|----|
| XGBoost | 117.93 | 159.45 | 2.66% | 0.537 | 0.609 |
| OLS Regression | 123.66 | 158.11 | 2.80% | 0.559 | 0.620 |
| Lasso | 123.39 | 160.11 | 2.79% | 0.557 | 0.610 |
| TFT | 128.27 | 170.82 | 2.88% | 0.584 | 0.551 |
| Historical Mean | 198.84 | 254.84 | 4.53% | 0.905 | -0.000 |
| LSTM | 253.86 | 310.53 | 5.68% | 1.177 | -0.412 |
| Naive Seasonal | 296.77 | 651.61 | 6.77% | 1.351 | -5.538 |
| Prophet | 389.46 | 422.30 | 8.67% | 1.773 | -1.746 |

XGBoost achieves the best MAE; OLS has the highest R². Both significantly outperform the deep learning models, consistent with the small training set (~4,500 daily observations) favoring lower-complexity models.

### Hourly by Borough (Global Models)

| Model | MAE | RMSE | MAPE | MASE | R² |
|-------|-----|------|------|------|----|
| TFT (global) | 4.99 | 6.63 | 19.44% | 0.682 | 0.893 |
| XGBoost (global) | 4.99 | 6.62 | 19.71% | 0.171 | 0.893 |
| OLS Regression (global) | 5.60 | 7.40 | 22.00% | 0.192 | 0.867 |
| LSTM (global) | 5.84 | 8.10 | 22.92% | 0.728 | 0.840 |

With ~160K+ hourly training samples, TFT and XGBoost tie at R²=0.893, demonstrating that deep learning benefits from larger datasets where it can leverage nonlinear patterns and temporal attention.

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
│   ├── settings.py              # Paths, URLs, constants, hyperparameter defaults
│   └── logging_config.py        # Shared logging setup
├── data/
│   ├── raw/                     # Downloaded CSVs (EMS, weather, holidays, ILI)
│   ├── interim/                 # Cleaned Parquet files
│   ├── processed/               # Feature-engineered, model-ready Parquet
│   └── sample/                  # Subset for dev mode (2023+)
├── src/
│   ├── acquisition/             # Data download scripts
│   │   ├── download_ems.py      # Bulk CSV streaming download
│   │   ├── download_weather.py  # NOAA ISD-Lite + GHCN-Daily
│   │   ├── download_flu.py      # CDC ILINet influenza data
│   │   └── generate_holidays.py # Federal + NYC holidays with COVID flags
│   ├── processing/              # Data cleaning and feature engineering
│   │   ├── clean_ems.py         # Polars lazy: type-cast, validate → Parquet
│   │   ├── clean_weather.py     # Parse ISD-Lite/GHCN, interpolate gaps
│   │   ├── aggregate.py         # Hourly-by-borough + daily-citywide counts
│   │   ├── features.py          # Calendar, weather, lag, rolling, ILI, COVID flags
│   │   └── create_sample.py     # Last 2 years for dev mode
│   ├── analysis/
│   │   └── eda.py               # Statistics → results/eda/ (no plots)
│   ├── models/
│   │   ├── splits.py            # Temporal train/val/test split logic
│   │   ├── prophet_model.py     # Daily + hourly Prophet
│   │   ├── xgboost_model.py     # XGBoost + Optuna + SHAP
│   │   ├── regression_model.py  # OLS + Lasso regression
│   │   ├── lstm_model.py        # LSTM with self-attention (PyTorch)
│   │   ├── tft_model.py         # Temporal Fusion Transformer (Lightning)
│   │   └── evaluate.py          # MAE, RMSE, MAPE, MASE, R²
│   └── visualization/           # Reads saved results, generates figures
│       ├── style.py             # Publication theme (300 DPI, serif, palettes)
│       ├── plot_eda.py          # 10 EDA figures
│       ├── plot_models.py       # Forecasts, components, importance, SHAP, coefficients, training curves
│       └── plot_evaluation.py   # Model comparison charts
├── results/
│   ├── eda/                     # EDA tables and statistics
│   ├── models/                  # Predictions, model artifacts, SHAP values
│   │   ├── prophet/             # Prophet forecasts and components
│   │   ├── xgboost/             # XGBoost predictions, SHAP, Optuna trials
│   │   ├── regression/          # OLS/Lasso coefficients, VIF, feature selection
│   │   ├── lstm/                # LSTM checkpoints, training curves
│   │   └── tft/                 # TFT checkpoints, variable importance, attention
│   ├── evaluation/              # model_comparison.csv
│   └── figures/                 # PNG + PDF figures (models/, evaluation/, eda/)
├── Makefile                     # Pipeline orchestration
├── requirements.txt             # Python dependencies
└── README.md
```

## Setup

Requires **Python 3.12+**. Deep learning models benefit from Apple Silicon (MPS) or CUDA GPU acceleration.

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
make download         # Download EMS, weather, holiday, and ILI data
make process          # Clean, aggregate, and engineer features
make eda              # Run exploratory data analysis
make models           # Train all models (daily + hourly)
make evaluate         # Compute metrics and compare against baselines
make visualize        # Generate all publication-quality figures
```

### Individual Models

```bash
make model-prophet      # Prophet (daily + hourly)
make model-xgboost      # XGBoost with Optuna (daily + hourly)
make model-regression   # OLS + Lasso (daily + hourly)
make model-lstm         # LSTM (daily + hourly)
make model-tft          # Temporal Fusion Transformer (daily + hourly)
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

## Features

Engineered features fall into six categories:

| Category | Examples |
|----------|----------|
| Calendar | day of week, month, is_weekend, is_holiday, Fourier terms (annual + weekly) |
| Weather | temperature (min/max/avg), precipitation, snow depth, wind speed, rain/snow flags |
| Lag | 1, 2, 3, 7, 14, 28, 365-day lagged incident counts |
| Rolling | 7/14/30-day rolling mean and standard deviation, expanding mean |
| Epidemiological | CDC ILI percentage and patient count (7-day lag) |
| Contextual | COVID lockdown/period flags, years since start, daylight hours, lunar phase |

## Key Design Decisions

- **Polars** for all data processing (handles 28.7M rows efficiently via lazy evaluation and streaming); Pandas only at the model interface
- **Parquet** as interchange format between pipeline stages (8.4 GB CSV → ~1.5 GB Parquet)
- **Visualization separated from analysis** — analysis scripts save results to files, visualization scripts read those files and generate figures, allowing figure regeneration without re-running models
- **Global hourly models** — XGBoost, OLS, LSTM, and TFT use a single model with borough as a feature (more data-efficient than per-borough models); Prophet trains per-borough
- **Lag features shifted by 1** to prevent data leakage in rolling statistics
- **Device-agnostic deep learning** — auto-detects MPS (Apple Silicon) > CUDA > CPU

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| MAPE | Mean Absolute Percentage Error (threshold: \|y\| > 0.5) |
| MASE | Mean Absolute Scaled Error (vs. seasonal naive baseline) |
| R² | Coefficient of determination |

## Dependencies

Core libraries: polars, pandas, pyarrow, prophet, xgboost, scikit-learn, optuna, shap, torch, lightning, pytorch-forecasting, statsmodels, holidays, matplotlib, seaborn, scipy. See [requirements.txt](requirements.txt) for full list.
