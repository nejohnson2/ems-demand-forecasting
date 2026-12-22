"""
Reusable visualization functions for EMS forecast evaluation.

Each function takes data as input and returns a matplotlib Figure,
making them callable from notebooks or scripts without side effects.
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

# ---------------------------------------------------------------------------
# Module-level style
# ---------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid")

COLORS = {
    "actual": "#1f1f1f",
    "XGBoost": "#2ca02c",
    "OLS": "#1f77b4",
    "Lasso": "#ff7f0e",
    "TFT": "#9467bd",
    "LSTM": "#d62728",
    "Prophet": "#8c564b",
    "SARIMAX": "#e377c2",
}


# ---------------------------------------------------------------------------
# 1. Daily incident counts over time
# ---------------------------------------------------------------------------
def plot_incidents_over_time(
    df: pd.DataFrame,
    city_name: str,
    date_col: str = "date",
    count_col: str = "incident_count",
) -> plt.Figure:
    """Line plot of daily incident counts with 30-day rolling mean and COVID shading."""
    fig, ax = plt.subplots(figsize=(10, 5))

    dates = pd.to_datetime(df[date_col])
    counts = df[count_col].values

    ax.plot(dates, counts, linewidth=0.6, alpha=0.5, color=COLORS["actual"], label="Daily")

    rolling = pd.Series(counts).rolling(window=30, min_periods=1).mean()
    ax.plot(dates, rolling, linewidth=2, color="#d62728", label="30-day rolling mean")

    # Shade COVID lockdown period (March -- June 2020)
    covid_start = pd.Timestamp("2020-03-01")
    covid_end = pd.Timestamp("2020-06-30")
    ax.axvspan(covid_start, covid_end, color="red", alpha=0.08, label="COVID lockdown")

    ax.set_title(f"{city_name}: Daily EMS Incidents", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Incident Count")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(frameon=True, fontsize=9)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Predicted vs Actual scatter
# ---------------------------------------------------------------------------
def plot_prediction_vs_actual(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    city_name: str = "",
) -> plt.Figure:
    """Density-colored scatter of predicted vs actual with R^2 and MAE annotation."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    fig, ax = plt.subplots(figsize=(7, 7))

    # Density coloring
    if len(y_true) > 2:
        try:
            xy = np.vstack([y_true, y_pred])
            density = stats.gaussian_kde(xy)(xy)
            idx = density.argsort()
            ax.scatter(
                y_true[idx], y_pred[idx], c=density[idx], cmap="viridis",
                s=12, alpha=0.7, edgecolors="none",
            )
        except np.linalg.LinAlgError:
            ax.scatter(y_true, y_pred, s=12, alpha=0.5, color=COLORS["actual"])
    else:
        ax.scatter(y_true, y_pred, s=12, alpha=0.5, color=COLORS["actual"])

    # Reference line
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())
    margin = (hi - lo) * 0.05
    ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin], "k--", linewidth=1, label="Perfect")
    ax.set_xlim(lo - margin, hi + margin)
    ax.set_ylim(lo - margin, hi + margin)
    ax.set_aspect("equal", adjustable="box")

    # Metrics annotation
    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    mae = np.mean(np.abs(y_true - y_pred))
    ax.text(
        0.05, 0.95,
        f"$R^2$ = {r2:.3f}\nMAE = {mae:.1f}",
        transform=ax.transAxes, fontsize=11,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8),
    )

    suffix = f" {city_name}" if city_name else ""
    ax.set_title(f"{model_name} — Predicted vs Actual{suffix}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Forecast overlay (multiple models)
# ---------------------------------------------------------------------------
def plot_forecast_overlay(
    df: pd.DataFrame,
    models: dict,
    date_col: str = "date",
    actual_col: str = "y_true",
    city_name: str = "",
) -> plt.Figure:
    """Time series overlay: actual as black line, each model as a colored line."""
    fig, ax = plt.subplots(figsize=(10, 5))

    dates = pd.to_datetime(df[date_col])
    ax.plot(dates, df[actual_col], color=COLORS["actual"], linewidth=1.5, label="Actual")

    for model_name, preds in models.items():
        color = COLORS.get(model_name, None)
        ax.plot(dates, preds, linewidth=1.2, alpha=0.8, color=color, label=model_name)

    ax.set_title(f"Forecast Overlay — {city_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Incident Count")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(frameon=True, fontsize=9, loc="upper right")
    fig.autofmt_xdate(rotation=30)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Residuals over time
# ---------------------------------------------------------------------------
def plot_residuals_over_time(
    dates,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    city_name: str = "",
) -> plt.Figure:
    """Residual scatter over time with zero line and sigma bands."""
    dates = pd.to_datetime(dates)
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.scatter(dates, residuals, s=8, alpha=0.4, color=COLORS.get(model_name, "#555555"))
    ax.axhline(0, color="red", linestyle="--", linewidth=1)

    sigma = residuals.std()
    ax.axhspan(-sigma, sigma, color="gray", alpha=0.12, label=r"$\pm 1\sigma$")
    ax.axhspan(-2 * sigma, 2 * sigma, color="gray", alpha=0.06, label=r"$\pm 2\sigma$")

    ax.set_title(f"{model_name} Residuals — {city_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(frameon=True, fontsize=9)
    fig.autofmt_xdate(rotation=30)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. Residual distribution (histogram + KDE)
# ---------------------------------------------------------------------------
def plot_residual_distribution(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    city_name: str = "",
) -> plt.Figure:
    """Histogram of residuals with KDE overlay and summary statistics."""
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(residuals, bins="auto", density=True, alpha=0.5, color=COLORS.get(model_name, "#555555"), edgecolor="white")

    # KDE overlay
    if len(residuals) > 2:
        kde = stats.gaussian_kde(residuals)
        x_grid = np.linspace(residuals.min(), residuals.max(), 300)
        ax.plot(x_grid, kde(x_grid), linewidth=2, color="black", label="KDE")

    ax.axvline(0, color="black", linestyle="--", linewidth=1)

    # Annotations
    mean = residuals.mean()
    std = residuals.std()
    skew = stats.skew(residuals)
    ax.text(
        0.95, 0.95,
        f"Mean = {mean:.2f}\nStd = {std:.2f}\nSkew = {skew:.2f}",
        transform=ax.transAxes, fontsize=10,
        verticalalignment="top", horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8),
    )

    suffix = f" {city_name}" if city_name else ""
    ax.set_title(f"{model_name} Residual Distribution —{suffix}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Residual (Actual - Predicted)")
    ax.set_ylabel("Density")
    ax.legend(frameon=True, fontsize=9)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. Error by day of week
# ---------------------------------------------------------------------------
def plot_error_by_day_of_week(
    dates,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    city_name: str = "",
) -> plt.Figure:
    """Box plot of absolute errors grouped by day of week."""
    dates = pd.to_datetime(dates)
    abs_error = np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))

    tmp = pd.DataFrame({"day": dates.dayofweek, "abs_error": abs_error})
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    grouped = [tmp.loc[tmp["day"] == d, "abs_error"].values for d in range(7)]

    fig, ax = plt.subplots(figsize=(8, 5))

    bp = ax.boxplot(
        grouped,
        labels=day_names,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.5),
    )
    color = COLORS.get(model_name, "#888888")
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    suffix = f" {city_name}" if city_name else ""
    ax.set_title(f"{model_name} Error by Day of Week —{suffix}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("|Error|")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7. Prediction intervals (fan chart)
# ---------------------------------------------------------------------------
def plot_prediction_intervals(
    dates,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower_95: np.ndarray,
    upper_95: np.ndarray,
    lower_80: np.ndarray = None,
    upper_80: np.ndarray = None,
    model_name: str = "Model",
    city_name: str = "",
) -> plt.Figure:
    """Fan chart with 95% (and optional 80%) prediction intervals."""
    dates = pd.to_datetime(dates)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    lower_95 = np.asarray(lower_95, dtype=float)
    upper_95 = np.asarray(upper_95, dtype=float)

    color = COLORS.get(model_name, "#1f77b4")

    fig, ax = plt.subplots(figsize=(10, 5))

    # 95% band
    ax.fill_between(dates, lower_95, upper_95, alpha=0.15, color=color, label="95% PI")

    # 80% band (if provided)
    if lower_80 is not None and upper_80 is not None:
        lower_80 = np.asarray(lower_80, dtype=float)
        upper_80 = np.asarray(upper_80, dtype=float)
        ax.fill_between(dates, lower_80, upper_80, alpha=0.30, color=color, label="80% PI")

    ax.plot(dates, y_true, ".", color=COLORS["actual"], markersize=3, alpha=0.6, label="Actual")
    ax.plot(dates, y_pred, linewidth=1.5, color=color, label=model_name)

    ax.set_title(f"{model_name} Prediction Intervals — {city_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Incident Count")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend(frameon=True, fontsize=9)
    fig.autofmt_xdate(rotation=30)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 8. Model comparison bar chart
# ---------------------------------------------------------------------------
def plot_model_comparison_bar(
    metrics_df: pd.DataFrame,
    metric: str = "MAE",
    city_name: str = "",
) -> plt.Figure:
    """Horizontal bar chart comparing a single metric across models."""
    df = metrics_df.sort_values(metric, ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8, max(4, len(df) * 0.6)))

    colors = [COLORS.get(m, "#888888") for m in df["model"]]
    ax.barh(df["model"], df[metric], color=colors, edgecolor="white", height=0.6)

    ax.set_xlabel(metric)
    ax.set_title(f"Model Comparison — {metric} ({city_name})", fontsize=14, fontweight="bold")
    ax.invert_yaxis()

    # Value labels on bars
    for idx, val in enumerate(df[metric]):
        ax.text(val, idx, f" {val:.2f}", va="center", fontsize=9)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Choropleth / spatial plots
# ---------------------------------------------------------------------------

def plot_incident_choropleth_panel(
    city_data: dict,
    figsize: tuple = (18, 6),
) -> plt.Figure:
    """Three-panel choropleth: one map per city colored by incident count.

    Parameters
    ----------
    city_data : dict
        Keyed by city display name.  Each value is a dict with:
        - "geo_df": GeoDataFrame with geometry and an "incident_count" column
        - "title": str (subplot title)
    figsize : tuple
        Overall figure size.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import geopandas as gpd
    from matplotlib.colors import Normalize
    from matplotlib import cm

    n = len(city_data)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for ax, (city_name, info) in zip(axes, city_data.items()):
        gdf = info["geo_df"]
        title = info.get("title", city_name)

        gdf.plot(
            column="incident_count",
            ax=ax,
            legend=True,
            cmap="YlOrRd",
            edgecolor="0.5",
            linewidth=0.3,
            legend_kwds={"shrink": 0.6, "label": "Incidents"},
            missing_kwds={"color": "lightgrey", "label": "No data"},
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_axis_off()

    fig.tight_layout()
    return fig


def build_nyc_zip_choropleth(
    incident_df: pd.DataFrame,
    zip_col: str = "zipcode",
) -> "gpd.GeoDataFrame":
    """Aggregate NYC incidents by zip code and join to Census ZCTA geometries.

    Downloads the Census Bureau ZCTA shapefile on first call (cached).

    Returns a GeoDataFrame with columns: zipcode, incident_count, geometry.
    """
    import geopandas as gpd

    # Aggregate
    counts = (
        incident_df[zip_col]
        .dropna()
        .astype(str)
        .str.strip()
        .value_counts()
        .rename_axis("ZCTA5CE20")
        .reset_index(name="incident_count")
    )

    # Census ZCTA shapefile (NYC zip codes start with 100xx-116xx)
    zcta_url = (
        "https://www2.census.gov/geo/tiger/TIGER2020/ZCTA520/tl_2020_us_zcta520.zip"
    )
    try:
        zcta = gpd.read_file(zcta_url)
    except Exception:
        # Fallback: try local cache
        from pathlib import Path
        cache = Path.home() / ".cache" / "census" / "tl_2020_us_zcta520.zip"
        if cache.exists():
            zcta = gpd.read_file(f"zip://{cache}")
        else:
            raise RuntimeError(
                "Could not download Census ZCTA shapefile. "
                "Download manually from " + zcta_url
            )

    # Filter to NYC-area zips (10xxx–11xxx), keep only those with incident data
    nyc_mask = zcta["ZCTA5CE20"].str.match(r"^1[01]\d{3}$")
    zcta_nyc = zcta[nyc_mask].copy()

    merged = zcta_nyc.merge(counts, on="ZCTA5CE20", how="inner")
    return merged


def build_sf_zip_choropleth(
    incident_df: pd.DataFrame,
    zip_col: str = "zipcode",
) -> "gpd.GeoDataFrame":
    """Aggregate SF incidents by zip code and join to ZCTA geometries."""
    import geopandas as gpd

    counts = (
        incident_df[zip_col]
        .dropna()
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .value_counts()
        .rename_axis("ZCTA5CE20")
        .reset_index(name="incident_count")
    )

    zcta_url = (
        "https://www2.census.gov/geo/tiger/TIGER2020/ZCTA520/tl_2020_us_zcta520.zip"
    )
    try:
        zcta = gpd.read_file(zcta_url)
    except Exception:
        from pathlib import Path
        cache = Path.home() / ".cache" / "census" / "tl_2020_us_zcta520.zip"
        if cache.exists():
            zcta = gpd.read_file(f"zip://{cache}")
        else:
            raise

    sf_mask = zcta["ZCTA5CE20"].str.match(r"^941\d{2}$")
    zcta_sf = zcta[sf_mask].copy()
    merged = zcta_sf.merge(counts, on="ZCTA5CE20", how="inner")
    return merged


def build_seattle_zip_choropleth(
    incident_df: pd.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
) -> "gpd.GeoDataFrame":
    """Spatial-join Seattle incident lat/lon into Census ZCTA zip boundaries.

    Returns a GeoDataFrame with zip code geometry and incident_count,
    matching the style of NYC and SF choropleths.
    """
    import geopandas as gpd
    from shapely.geometry import Point

    df = incident_df.dropna(subset=[lat_col, lon_col]).copy()

    # Build point GeoDataFrame from lat/lon
    geometry = [Point(xy) for xy in zip(df[lon_col], df[lat_col])]
    points = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

    # Load Census ZCTA shapefile
    zcta_url = (
        "https://www2.census.gov/geo/tiger/TIGER2020/ZCTA520/tl_2020_us_zcta520.zip"
    )
    try:
        zcta = gpd.read_file(zcta_url)
    except Exception:
        from pathlib import Path
        cache = Path.home() / ".cache" / "census" / "tl_2020_us_zcta520.zip"
        if cache.exists():
            zcta = gpd.read_file(f"zip://{cache}")
        else:
            raise

    # Filter to Seattle-area zips (981xx)
    sea_mask = zcta["ZCTA5CE20"].str.match(r"^981\d{2}$")
    zcta_sea = zcta[sea_mask].copy()

    # Spatial join: assign each incident to a zip code polygon
    joined = gpd.sjoin(points, zcta_sea[["ZCTA5CE20", "geometry"]], how="inner", predicate="within")

    # Aggregate counts per zip
    counts = (
        joined.groupby("ZCTA5CE20")
        .size()
        .reset_index(name="incident_count")
    )

    merged = zcta_sea.merge(counts, on="ZCTA5CE20", how="inner")
    return merged
