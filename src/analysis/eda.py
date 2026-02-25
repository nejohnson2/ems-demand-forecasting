"""
Comprehensive Exploratory Data Analysis for EMS incidents.

Saves all statistics, tables, and intermediate results to results/eda/.
Does NOT produce any plots — visualization is a separate step.
"""
import json

import polars as pl
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import STL

from config.logging_config import setup_logging
from config.settings import (
    BOROUGHS,
    EMS_CLEANED_PARQUET,
    PROCESSED_DIR,
    RESULTS_DIR,
)

logger = setup_logging("analysis.eda")

EDA_DIR = RESULTS_DIR / "eda"


def run_eda() -> None:
    """Run all EDA analyses and save results."""
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading cleaned EMS data...")
    df = pl.read_parquet(EMS_CLEANED_PARQUET)
    logger.info(f"Loaded {df.height:,} rows, {df.width} columns")

    daily = pl.read_parquet(PROCESSED_DIR / "ts_daily_citywide.parquet")
    hourly = pl.read_parquet(PROCESSED_DIR / "ts_hourly_borough.parquet")

    _dataset_overview(df)
    _temporal_patterns(df, daily)
    _borough_analysis(df)
    _call_type_analysis(df)
    _response_time_analysis(df)
    _covid_impact(daily)
    _stationarity_tests(daily)
    _weather_correlation(daily)

    logger.info(f"EDA complete. All results saved to {EDA_DIR}")


def _dataset_overview(df: pl.DataFrame) -> None:
    """Basic dataset statistics."""
    logger.info("Computing dataset overview...")

    overview = {
        "total_rows": df.height,
        "total_columns": df.width,
        "date_range_start": str(df["incident_datetime"].min()),
        "date_range_end": str(df["incident_datetime"].max()),
        "columns": df.columns,
    }

    # Null counts per column
    null_counts = {}
    for col in df.columns:
        nc = df[col].null_count()
        if nc > 0:
            null_counts[col] = {
                "null_count": nc,
                "null_pct": round(nc / df.height * 100, 2),
            }
    overview["null_summary"] = null_counts

    # Rows per year
    year_counts = (
        df.with_columns(pl.col("incident_datetime").dt.year().alias("year"))
        .group_by("year")
        .agg(pl.count().alias("count"))
        .sort("year")
    )
    overview["rows_per_year"] = {
        str(r["year"]): r["count"]
        for r in year_counts.iter_rows(named=True)
    }

    with open(EDA_DIR / "dataset_overview.json", "w") as f:
        json.dump(overview, f, indent=2, default=str)
    logger.info("  → dataset_overview.json")


def _temporal_patterns(df: pl.DataFrame, daily: pl.DataFrame) -> None:
    """Analyze temporal patterns in incident counts."""
    logger.info("Analyzing temporal patterns...")

    # Monthly pattern (across all years)
    monthly = (
        df.with_columns(pl.col("incident_datetime").dt.month().alias("month"))
        .group_by("month")
        .agg(pl.count().alias("count"))
        .sort("month")
    )
    monthly.write_csv(EDA_DIR / "monthly_pattern.csv")

    # Day of week pattern
    dow = (
        df.with_columns(pl.col("incident_datetime").dt.weekday().alias("dow"))
        .group_by("dow")
        .agg(pl.count().alias("count"))
        .sort("dow")
    )
    dow.write_csv(EDA_DIR / "day_of_week_pattern.csv")

    # Hour of day pattern (overall and by borough)
    hod = (
        df.with_columns(pl.col("incident_datetime").dt.hour().alias("hour"))
        .group_by("hour")
        .agg(pl.count().alias("count"))
        .sort("hour")
    )
    hod.write_csv(EDA_DIR / "hour_of_day_pattern.csv")

    # Hour of day by borough
    hod_borough = (
        df.filter(pl.col("borough").is_in(BOROUGHS))
        .with_columns(pl.col("incident_datetime").dt.hour().alias("hour"))
        .group_by(["hour", "borough"])
        .agg(pl.count().alias("count"))
        .sort(["hour", "borough"])
    )
    hod_borough.write_csv(EDA_DIR / "hour_of_day_by_borough.csv")

    # Monthly heatmap: month × year
    month_year = (
        df.with_columns(
            pl.col("incident_datetime").dt.year().alias("year"),
            pl.col("incident_datetime").dt.month().alias("month"),
        )
        .group_by(["year", "month"])
        .agg(pl.count().alias("count"))
        .sort(["year", "month"])
    )
    month_year.write_csv(EDA_DIR / "month_year_heatmap.csv")

    # Annual trend
    annual = (
        daily.with_columns(pl.col("date").dt.year().alias("year"))
        .group_by("year")
        .agg(
            pl.col("incident_count").sum().alias("total"),
            pl.col("incident_count").mean().alias("daily_avg"),
        )
        .sort("year")
    )
    annual.write_csv(EDA_DIR / "annual_trend.csv")

    logger.info("  → temporal pattern CSVs")


def _borough_analysis(df: pl.DataFrame) -> None:
    """Analyze borough-level patterns."""
    logger.info("Analyzing borough patterns...")

    borough_summary = (
        df.group_by("borough")
        .agg(
            pl.count().alias("total_incidents"),
            pl.col("dispatch_response_seconds")
            .filter(pl.col("valid_dispatch_time"))
            .mean()
            .alias("avg_dispatch_seconds"),
            pl.col("incident_response_seconds")
            .filter(pl.col("valid_incident_time"))
            .mean()
            .alias("avg_response_seconds"),
            pl.col("incident_response_seconds")
            .filter(pl.col("valid_incident_time"))
            .median()
            .alias("median_response_seconds"),
        )
        .sort("total_incidents", descending=True)
    )
    borough_summary.write_csv(EDA_DIR / "borough_summary.csv")

    # Borough trend over years
    borough_annual = (
        df.filter(pl.col("borough").is_in(BOROUGHS))
        .with_columns(pl.col("incident_datetime").dt.year().alias("year"))
        .group_by(["year", "borough"])
        .agg(pl.count().alias("count"))
        .sort(["year", "borough"])
    )
    borough_annual.write_csv(EDA_DIR / "borough_annual_trend.csv")

    logger.info("  → borough analysis CSVs")


def _call_type_analysis(df: pl.DataFrame) -> None:
    """Analyze call type distribution and trends."""
    logger.info("Analyzing call types...")

    # Top call types
    call_types = (
        df.group_by("initial_call_type")
        .agg(pl.count().alias("count"))
        .sort("count", descending=True)
    )
    call_types.write_csv(EDA_DIR / "call_type_distribution.csv")

    # Call type × severity
    ct_severity = (
        df.group_by(["initial_call_type", "initial_severity_level_code"])
        .agg(pl.count().alias("count"))
        .sort(["initial_call_type", "initial_severity_level_code"])
    )
    ct_severity.write_csv(EDA_DIR / "call_type_severity.csv")

    # Top 10 call types over time (annual)
    top10 = call_types.head(10)["initial_call_type"].to_list()
    ct_annual = (
        df.filter(pl.col("initial_call_type").is_in(top10))
        .with_columns(pl.col("incident_datetime").dt.year().alias("year"))
        .group_by(["year", "initial_call_type"])
        .agg(pl.count().alias("count"))
        .sort(["year", "initial_call_type"])
    )
    ct_annual.write_csv(EDA_DIR / "call_type_annual_trend.csv")

    logger.info("  → call type CSVs")


def _response_time_analysis(df: pl.DataFrame) -> None:
    """Analyze response time distributions."""
    logger.info("Analyzing response times...")

    # Filter to valid response times and reasonable values (<1 hour)
    valid = df.filter(
        pl.col("valid_incident_time")
        & (pl.col("incident_response_seconds") > 0)
        & (pl.col("incident_response_seconds") < 3600)
    )

    # Overall statistics
    stats = {
        "dispatch_response": {
            "mean": float(
                valid.filter(pl.col("valid_dispatch_time"))
                ["dispatch_response_seconds"]
                .mean()
            ),
            "median": float(
                valid.filter(pl.col("valid_dispatch_time"))
                ["dispatch_response_seconds"]
                .median()
            ),
            "p90": float(
                valid.filter(pl.col("valid_dispatch_time"))
                ["dispatch_response_seconds"]
                .quantile(0.9)
            ),
            "p95": float(
                valid.filter(pl.col("valid_dispatch_time"))
                ["dispatch_response_seconds"]
                .quantile(0.95)
            ),
        },
        "incident_response": {
            "mean": float(valid["incident_response_seconds"].mean()),
            "median": float(valid["incident_response_seconds"].median()),
            "p90": float(valid["incident_response_seconds"].quantile(0.9)),
            "p95": float(valid["incident_response_seconds"].quantile(0.95)),
        },
    }

    with open(EDA_DIR / "response_time_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # Response time by borough
    rt_borough = (
        valid.filter(pl.col("borough").is_in(BOROUGHS))
        .group_by("borough")
        .agg(
            pl.col("incident_response_seconds").mean().alias("mean"),
            pl.col("incident_response_seconds").median().alias("median"),
            pl.col("incident_response_seconds").quantile(0.9).alias("p90"),
        )
        .sort("borough")
    )
    rt_borough.write_csv(EDA_DIR / "response_time_by_borough.csv")

    # Response time by hour of day
    rt_hour = (
        valid.with_columns(
            pl.col("incident_datetime").dt.hour().alias("hour")
        )
        .group_by("hour")
        .agg(
            pl.col("incident_response_seconds").mean().alias("mean"),
            pl.col("incident_response_seconds").median().alias("median"),
        )
        .sort("hour")
    )
    rt_hour.write_csv(EDA_DIR / "response_time_by_hour.csv")

    # Annual trend in response times
    rt_annual = (
        valid.with_columns(
            pl.col("incident_datetime").dt.year().alias("year")
        )
        .group_by("year")
        .agg(
            pl.col("incident_response_seconds").mean().alias("mean"),
            pl.col("incident_response_seconds").median().alias("median"),
        )
        .sort("year")
    )
    rt_annual.write_csv(EDA_DIR / "response_time_annual_trend.csv")

    logger.info("  → response time analysis files")


def _covid_impact(daily: pl.DataFrame) -> None:
    """Analyze COVID-19 impact on EMS demand."""
    logger.info("Analyzing COVID impact...")

    # Compare 2019 vs 2020 vs 2021 by month
    covid_years = (
        daily.with_columns(
            pl.col("date").dt.year().alias("year"),
            pl.col("date").dt.month().alias("month"),
        )
        .filter(pl.col("year").is_in([2019, 2020, 2021, 2022, 2023]))
        .group_by(["year", "month"])
        .agg(
            pl.col("incident_count").sum().alias("total"),
            pl.col("incident_count").mean().alias("daily_avg"),
        )
        .sort(["year", "month"])
    )
    covid_years.write_csv(EDA_DIR / "covid_monthly_comparison.csv")

    # Weekly rolling average around COVID period
    covid_window = daily.filter(
        (pl.col("date") >= pl.lit("2019-06-01").str.to_date("%Y-%m-%d"))
        & (pl.col("date") <= pl.lit("2022-06-30").str.to_date("%Y-%m-%d"))
    ).with_columns(
        pl.col("incident_count")
        .rolling_mean(window_size=7)
        .alias("rolling_7d_avg")
    )
    covid_window.write_csv(EDA_DIR / "covid_rolling_avg.csv")

    logger.info("  → COVID impact CSVs")


def _stationarity_tests(daily: pl.DataFrame) -> None:
    """Run ADF tests and seasonal decomposition."""
    logger.info("Running stationarity tests...")

    series = daily["incident_count"].to_pandas()

    # Augmented Dickey-Fuller test
    adf_result = adfuller(series.dropna(), maxlag=30)
    adf_stats = {
        "adf_statistic": float(adf_result[0]),
        "p_value": float(adf_result[1]),
        "lags_used": int(adf_result[2]),
        "n_observations": int(adf_result[3]),
        "critical_values": {k: float(v) for k, v in adf_result[4].items()},
        "is_stationary_5pct": bool(adf_result[1] < 0.05),
    }

    with open(EDA_DIR / "stationarity_tests.json", "w") as f:
        json.dump(adf_stats, f, indent=2)

    # STL decomposition (period=365 for annual, requires enough data)
    logger.info("Running STL decomposition (annual, period=365)...")
    stl = STL(series.dropna(), period=365, robust=True)
    stl_result = stl.fit()

    # Save components for plotting
    stl_df = pl.DataFrame({
        "date": daily.filter(pl.col("incident_count").is_not_null())["date"],
        "observed": stl_result.observed,
        "trend": stl_result.trend,
        "seasonal": stl_result.seasonal,
        "resid": stl_result.resid,
    })
    stl_df.write_csv(EDA_DIR / "stl_decomposition.csv")

    logger.info(f"  ADF statistic: {adf_stats['adf_statistic']:.4f}")
    logger.info(f"  ADF p-value: {adf_stats['p_value']:.6f}")
    logger.info(f"  Stationary at 5%: {adf_stats['is_stationary_5pct']}")
    logger.info("  → stationarity test files")


def _weather_correlation(daily: pl.DataFrame) -> None:
    """Compute correlations between daily incidents and weather."""
    logger.info("Computing weather correlations...")

    features_path = PROCESSED_DIR / "features_daily_citywide.parquet"
    if not features_path.exists():
        logger.warning("Daily features not found, skipping weather correlation")
        return

    features = pl.read_parquet(features_path)

    weather_cols = [
        c
        for c in features.columns
        if c
        in [
            "tmax",
            "tmin",
            "tavg",
            "prcp",
            "snow",
            "snwd",
            "temp_range",
            "air_temp",
            "wind_speed",
        ]
    ]

    if not weather_cols:
        logger.warning("No weather columns found in features")
        return

    # Compute correlations
    correlations = {}
    for col in weather_cols:
        valid = features.filter(
            pl.col(col).is_not_null() & pl.col("incident_count").is_not_null()
        )
        if valid.height > 100:
            corr = valid.select(
                pl.corr("incident_count", col).alias("correlation")
            ).item()
            correlations[col] = round(float(corr), 4)

    with open(EDA_DIR / "weather_correlations.json", "w") as f:
        json.dump(correlations, f, indent=2)

    for col, corr in sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True):
        logger.info(f"  {col}: r={corr:.4f}")

    logger.info("  → weather_correlations.json")


if __name__ == "__main__":
    run_eda()
