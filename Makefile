.PHONY: all dev download process eda models evaluate visualize clean \
       download-ems download-weather download-holidays download-flu \
       clean-data aggregate features create-sample \
       model-xgboost model-regression \
       ablation multistep uncertainty \
       viz-eda viz-models viz-eval paper \
       all-cities download-all process-all models-all \
       download-nyc download-sf download-seattle \
       process-nyc process-sf process-seattle \
       models-nyc models-sf models-seattle \
       ablation-all multistep-all uncertainty-all \
       aggregate-zipcode download-acs merge-acs \
       analyze-spatial analyze-sdoh analyze-equity \
       viz-urban-health nature-cities

# Configuration
PYTHON = .venv/bin/python
DATA_MODE ?= full
CITY ?= nyc

# ============================================================
# Full pipeline (single city, default: nyc)
# ============================================================
all: download process eda models evaluate visualize

# ============================================================
# Multi-city pipeline (NYC, SF, Seattle)
# ============================================================
all-cities: process-nyc process-sf process-seattle

download-all: download-nyc download-sf download-seattle
process-all: process-nyc process-sf process-seattle
models-all: models-nyc models-sf models-seattle

# ── NYC ────────────────────────────────────────────────────────
download-nyc:
	CITY=nyc $(PYTHON) -m src.acquisition.download_ems --city nyc
	CITY=nyc $(PYTHON) -m src.acquisition.download_weather --city nyc
	CITY=nyc $(PYTHON) -m src.acquisition.generate_holidays --city nyc
	CITY=nyc $(PYTHON) -m src.acquisition.download_flu --city nyc

process-nyc: download-nyc
	CITY=nyc $(PYTHON) -m src.processing.clean_ems --city nyc
	CITY=nyc $(PYTHON) -m src.processing.clean_weather --city nyc
	CITY=nyc $(PYTHON) -m src.processing.aggregate --city nyc
	CITY=nyc $(PYTHON) -m src.processing.features --city nyc

models-nyc:
	CITY=nyc $(PYTHON) -m src.models.xgboost_model --granularity daily
	CITY=nyc $(PYTHON) -m src.models.xgboost_model --granularity hourly
	CITY=nyc $(PYTHON) -m src.models.regression_model --granularity daily
	CITY=nyc $(PYTHON) -m src.models.regression_model --granularity hourly

# ── San Francisco ──────────────────────────────────────────────
download-sf:
	CITY=sf $(PYTHON) -m src.acquisition.download_ems --city sf
	CITY=sf $(PYTHON) -m src.acquisition.download_weather --city sf
	CITY=sf $(PYTHON) -m src.acquisition.generate_holidays --city sf
	CITY=sf $(PYTHON) -m src.acquisition.download_flu --city sf

process-sf: download-sf
	CITY=sf $(PYTHON) -m src.processing.clean_sf --city sf
	CITY=sf $(PYTHON) -m src.processing.clean_weather --city sf
	CITY=sf $(PYTHON) -m src.processing.aggregate --city sf
	CITY=sf $(PYTHON) -m src.processing.features --city sf

models-sf:
	CITY=sf $(PYTHON) -m src.models.xgboost_model --granularity daily
	CITY=sf $(PYTHON) -m src.models.xgboost_model --granularity hourly
	CITY=sf $(PYTHON) -m src.models.regression_model --granularity daily
	CITY=sf $(PYTHON) -m src.models.regression_model --granularity hourly

# ── Seattle ───────────────────────────────────────────────────
download-seattle:
	CITY=seattle $(PYTHON) -m src.acquisition.download_ems --city seattle
	CITY=seattle $(PYTHON) -m src.acquisition.download_weather --city seattle
	CITY=seattle $(PYTHON) -m src.acquisition.generate_holidays --city seattle
	CITY=seattle $(PYTHON) -m src.acquisition.download_flu --city seattle

process-seattle: download-seattle
	CITY=seattle $(PYTHON) -m src.processing.clean_seattle --city seattle
	CITY=seattle $(PYTHON) -m src.processing.clean_weather --city seattle
	CITY=seattle $(PYTHON) -m src.processing.aggregate --city seattle
	CITY=seattle $(PYTHON) -m src.processing.features --city seattle

models-seattle:
	CITY=seattle $(PYTHON) -m src.models.xgboost_model --granularity daily
	CITY=seattle $(PYTHON) -m src.models.xgboost_model --granularity hourly
	CITY=seattle $(PYTHON) -m src.models.regression_model --granularity daily
	CITY=seattle $(PYTHON) -m src.models.regression_model --granularity hourly

# ============================================================
# Legacy single-city targets (backward-compatible, use CITY env)
# ============================================================
download: download-ems download-weather download-holidays download-flu

download-ems:
	$(PYTHON) -m src.acquisition.download_ems --city $(CITY)

download-weather:
	$(PYTHON) -m src.acquisition.download_weather --city $(CITY)

download-holidays:
	$(PYTHON) -m src.acquisition.generate_holidays --city $(CITY)

download-flu:
	$(PYTHON) -m src.acquisition.download_flu --city $(CITY)

# ============================================================
# Data Processing (legacy single-city)
# ============================================================
process: clean-data aggregate features

clean-data:
	$(PYTHON) -m src.processing.clean_ems --city $(CITY)
	$(PYTHON) -m src.processing.clean_weather --city $(CITY)

aggregate:
	$(PYTHON) -m src.processing.aggregate --city $(CITY)

features:
	$(PYTHON) -m src.processing.features --city $(CITY)

# ============================================================
# Analysis
# ============================================================
eda:
	$(PYTHON) -m src.analysis.eda

# ============================================================
# Modeling (legacy single-city)
# ============================================================
models: model-xgboost model-regression

model-xgboost:
	$(PYTHON) -m src.models.xgboost_model --granularity daily
	$(PYTHON) -m src.models.xgboost_model --granularity hourly

model-regression:
	$(PYTHON) -m src.models.regression_model --granularity daily
	$(PYTHON) -m src.models.regression_model --granularity hourly

# ============================================================
# Evaluation
# ============================================================
evaluate:
	$(PYTHON) -m src.models.evaluate

# ============================================================
# Extended analyses
# ============================================================
ablation:
	$(PYTHON) -m src.models.ablation --city $(CITY)

multistep:
	$(PYTHON) -m src.models.multistep --city $(CITY)

uncertainty:
	$(PYTHON) -m src.models.uncertainty --city $(CITY)

ablation-all:
	$(PYTHON) -m src.models.ablation --city nyc
	$(PYTHON) -m src.models.ablation --city sf
	$(PYTHON) -m src.models.ablation --city seattle

multistep-all:
	$(PYTHON) -m src.models.multistep --city nyc
	$(PYTHON) -m src.models.multistep --city sf
	$(PYTHON) -m src.models.multistep --city seattle

uncertainty-all:
	$(PYTHON) -m src.models.uncertainty --city nyc
	$(PYTHON) -m src.models.uncertainty --city sf
	$(PYTHON) -m src.models.uncertainty --city seattle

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
# Nature Cities: Urban health infrastructure pipeline
# ============================================================
aggregate-zipcode:
	$(PYTHON) -m src.processing.aggregate_zipcode --city nyc
	$(PYTHON) -m src.processing.aggregate_zipcode --city sf
	$(PYTHON) -m src.processing.aggregate_zipcode --city seattle

download-acs:
	$(PYTHON) -m src.acquisition.download_acs

merge-acs:
	$(PYTHON) -m src.processing.merge_acs_ems --city nyc
	$(PYTHON) -m src.processing.merge_acs_ems --city sf
	$(PYTHON) -m src.processing.merge_acs_ems --city seattle

analyze-spatial:
	$(PYTHON) -m src.analysis.spatial_demand --city nyc
	$(PYTHON) -m src.analysis.spatial_demand --city sf
	$(PYTHON) -m src.analysis.spatial_demand --city seattle

analyze-sdoh:
	$(PYTHON) -m src.analysis.sdoh_analysis --city nyc
	$(PYTHON) -m src.analysis.sdoh_analysis --city sf
	$(PYTHON) -m src.analysis.sdoh_analysis --city seattle

analyze-equity:
	$(PYTHON) -m src.analysis.equity_analysis --city nyc
	$(PYTHON) -m src.analysis.equity_analysis --city sf
	$(PYTHON) -m src.analysis.equity_analysis --city seattle

viz-urban-health:
	$(PYTHON) -m src.visualization.plot_urban_health

nature-cities: aggregate-zipcode download-acs merge-acs \
    analyze-spatial analyze-sdoh analyze-equity \
    viz-urban-health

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

clean-city:
	rm -rf data/interim/$(CITY)/* data/processed/$(CITY)/*
	rm -rf results/$(CITY)/*

# ============================================================
# Paper compilation
# ============================================================
paper:
	$(MAKE) -C paper all
