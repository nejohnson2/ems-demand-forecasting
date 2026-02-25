.PHONY: all dev download process eda models evaluate visualize clean \
       download-ems download-weather download-holidays download-flu \
       clean-data aggregate features create-sample \
       model-prophet model-xgboost model-regression model-lstm model-tft \
       viz-eda viz-models viz-eval paper

# Configuration
PYTHON = .venv/bin/python
DATA_MODE ?= full

# ============================================================
# Full pipeline
# ============================================================
all: download process eda models evaluate visualize

# ============================================================
# Data Acquisition
# ============================================================
download: download-ems download-weather download-holidays download-flu

download-ems:
	$(PYTHON) -m src.acquisition.download_ems

download-weather:
	$(PYTHON) -m src.acquisition.download_weather

download-holidays:
	$(PYTHON) -m src.acquisition.generate_holidays

download-flu:
	$(PYTHON) -m src.acquisition.download_flu

# ============================================================
# Data Processing
# ============================================================
process: clean-data aggregate features

clean-data:
	$(PYTHON) -m src.processing.clean_ems
	$(PYTHON) -m src.processing.clean_weather

aggregate:
	$(PYTHON) -m src.processing.aggregate

features:
	$(PYTHON) -m src.processing.features

# ============================================================
# Analysis
# ============================================================
eda:
	$(PYTHON) -m src.analysis.eda

# ============================================================
# Modeling
# ============================================================
models: model-prophet model-xgboost model-regression model-lstm model-tft

model-prophet:
	$(PYTHON) -m src.models.prophet_model --granularity daily
	$(PYTHON) -m src.models.prophet_model --granularity hourly

model-xgboost:
	$(PYTHON) -m src.models.xgboost_model --granularity daily
	$(PYTHON) -m src.models.xgboost_model --granularity hourly

model-regression:
	$(PYTHON) -m src.models.regression_model --granularity daily
	$(PYTHON) -m src.models.regression_model --granularity hourly

model-lstm:
	$(PYTHON) -m src.models.lstm_model --granularity daily
	$(PYTHON) -m src.models.lstm_model --granularity hourly

model-tft:
	$(PYTHON) -m src.models.tft_model --granularity daily
	$(PYTHON) -m src.models.tft_model --granularity hourly

# ============================================================
# Evaluation
# ============================================================
evaluate:
	$(PYTHON) -m src.models.evaluate

# ============================================================
# Visualization (completely separate from analysis)
# ============================================================
visualize: viz-eda viz-models viz-eval

viz-eda:
	$(PYTHON) -m src.visualization.plot_eda

viz-models:
	$(PYTHON) -m src.visualization.plot_models

viz-eval:
	$(PYTHON) -m src.visualization.plot_evaluation

# ============================================================
# Development mode (sample data, fast iteration)
# ============================================================
dev: create-sample
	DATA_MODE=sample $(MAKE) process eda models evaluate visualize

create-sample:
	$(PYTHON) -m src.processing.create_sample

# ============================================================
# Utilities
# ============================================================
clean:
	rm -rf data/interim/* data/processed/* data/sample/*
	rm -rf results/eda/* results/models/* results/evaluation/* results/figures/*

clean-models:
	rm -rf results/models/* results/evaluation/*

# ============================================================
# Paper compilation
# ============================================================
paper:
	$(MAKE) -C paper all
