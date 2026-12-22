"""
Nature Cities figures for the urban health infrastructure paper.

Six main figures + extended data figures. Each function reads saved
analysis results and generates publication-quality figures.

Figures:
1. Multi-city demand geography (choropleth)
2. Temporal signals as urban health indicators
3. SDoH and demand correlations
4. Feature importance as urban health signals
5. Spatial equity in forecast errors
6. NYC health category decomposition
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib import cm

from config.logging_config import setup_logging
from config.settings import CITY_CONFIGS, DATA_DIR, RESULTS_DIR, city_paths

logger = setup_logging("visualization.plot_urban_health")

# ── Publication style ──────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

CITY_COLORS = {"nyc": "#1f77b4", "sf": "#ff7f0e", "seattle": "#2ca02c"}
CITY_NAMES = {"nyc": "New York City", "sf": "San Francisco", "seattle": "Seattle"}

HEALTH_CATEGORY_COLORS = {
    "General Medical": "#1f77b4",
    "Trauma": "#ff7f0e",
    "Behavioral Health": "#d62728",
    "Respiratory": "#9467bd",
    "Substance-Related": "#8c564b",
    "Cardiac": "#e377c2",
}

HEALTH_CATEGORIES = {
    "sick": "General Medical",
    "injury": "Trauma",
    "edp": "Behavioral Health",
    "diffbr": "Respiratory",
    "drug": "Substance-Related",
    "card": "Cardiac",
}

# SHAP feature groupings for urban health interpretation
URBAN_HEALTH_GROUPS = {
    "Temporal rhythms\nof urban life": [
        "day_of_week", "is_weekend", "hour_of_day",
        "sin_weekly", "cos_weekly",
    ],
    "Seasonal\nhealth burden": [
        "sin_annual", "cos_annual", "daylight_hours",
        "month", "quarter", "day_of_year",
    ],
    "Acute\nenvironmental\nstress": [
        "tmax", "tmin", "tavg", "prcp", "snow", "snwd",
        "awnd", "temp_range", "is_rain", "is_snow",
    ],
    "Infectious disease\nsurveillance": [
        "ili_pct_lag7", "num_ili_lag7",
    ],
    "Pandemic\ndisruption": [
        "is_covid_lockdown", "is_covid_period",
    ],
    "Demand\npersistence": [
        "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_28", "lag_365",
        "rolling_mean_7", "rolling_mean_14", "rolling_mean_30",
        "rolling_std_7", "rolling_std_14", "rolling_std_30",
        "expanding_mean",
    ],
}

PAPER_DIR = Path(__file__).parent.parent.parent / "paper" / "figures"


def _ensure_output_dir():
    """Ensure the paper figures directory exists."""
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    return PAPER_DIR


def figure1_demand_geography() -> plt.Figure | None:
    """Figure 1: Three-panel choropleth of EMS demand per 1,000 by ZCTA."""
    try:
        import geopandas as gpd
    except ImportError:
        logger.warning("geopandas not installed — skipping Figure 1")
        return None

    from config.settings import ZCTA_PATTERNS

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    cities = ["nyc", "sf", "seattle"]

    for ax, city_key in zip(axes, cities):
        paths = city_paths(city_key)
        merged_path = paths["processed_dir"] / "zcta_ems_acs.parquet"

        if not merged_path.exists():
            ax.text(0.5, 0.5, f"No data for {city_key}", transform=ax.transAxes,
                    ha="center", va="center")
            ax.set_title(CITY_NAMES[city_key])
            continue

        df = pd.read_parquet(merged_path)

        # Load ZCTA geometries
        pattern = ZCTA_PATTERNS[city_key]
        zcta_gdf = _load_zcta_geometries(city_key, pattern)

        if zcta_gdf is None:
            ax.text(0.5, 0.5, "No geometry", transform=ax.transAxes,
                    ha="center", va="center")
            ax.set_title(CITY_NAMES[city_key])
            continue

        # Merge
        merged = zcta_gdf.merge(
            df[["zipcode", "incidents_per_1000"]],
            left_on="ZCTA5CE20", right_on="zipcode", how="inner",
        )

        if len(merged) == 0:
            ax.text(0.5, 0.5, "No matches", transform=ax.transAxes,
                    ha="center", va="center")
            ax.set_title(CITY_NAMES[city_key])
            continue

        merged.plot(
            column="incidents_per_1000",
            ax=ax,
            legend=True,
            cmap="YlOrRd",
            edgecolor="0.5",
            linewidth=0.3,
            legend_kwds={"shrink": 0.6, "label": "Incidents per 1,000"},
            missing_kwds={"color": "lightgrey"},
        )
        ax.set_title(CITY_NAMES[city_key], fontweight="bold")
        ax.set_axis_off()

    fig.suptitle(
        "EMS Demand Rate by Neighborhood",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    out = _ensure_output_dir()
    fig.savefig(out / "fig1_demand_geography.pdf")
    fig.savefig(out / "fig1_demand_geography.png")
    logger.info(f"Figure 1 saved to {out}")
    return fig


def figure2_temporal_signals() -> plt.Figure:
    """Figure 2: Temporal signals interpreted as urban health indicators.

    Panels: (a) weekly cycle, (b) annual cycle + ILI, (c) temperature-demand,
    (d) COVID disruption and recovery.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Load NYC daily features (primary city)
    nyc_paths = city_paths("nyc")
    feat_path = nyc_paths["processed_dir"] / "features_daily_citywide.parquet"

    if not feat_path.exists():
        logger.warning("NYC features not found — creating placeholder Figure 2")
        fig.suptitle("Temporal Health Signals (data not yet generated)", fontsize=13)
        fig.tight_layout()
        return fig

    df = pd.read_parquet(feat_path)
    if isinstance(df, pd.DataFrame):
        pass  # Already pandas
    else:
        import polars as pl
        df = pl.read_parquet(feat_path).to_pandas()

    df["date"] = pd.to_datetime(df["date"])

    # (a) Weekly cycle — demand by day of week
    ax = axes[0, 0]
    if "day_of_week" in df.columns and "incident_count" in df.columns:
        dow_avg = df.groupby("day_of_week")["incident_count"].mean()
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        ax.bar(range(7), dow_avg.values, color=CITY_COLORS["nyc"], alpha=0.7)
        ax.set_xticks(range(7))
        ax.set_xticklabels(day_names)
        ax.set_ylabel("Avg daily incidents")
        ax.set_title("a. Weekly rhythm of urban life", fontweight="bold")

    # (b) Annual cycle + ILI overlay
    ax = axes[0, 1]
    if "day_of_year" in df.columns and "incident_count" in df.columns:
        monthly = df.set_index("date")["incident_count"].resample("ME").mean()
        ax.plot(monthly.index, monthly.values, color=CITY_COLORS["nyc"],
                linewidth=1.5, label="EMS demand")
        ax.set_ylabel("Avg daily incidents", color=CITY_COLORS["nyc"])

        if "ili_pct_lag7" in df.columns:
            ax2 = ax.twinx()
            ili_monthly = df.set_index("date")["ili_pct_lag7"].resample("ME").mean()
            ax2.plot(ili_monthly.index, ili_monthly.values, color="#d62728",
                     linewidth=1.5, alpha=0.7, label="ILI rate")
            ax2.set_ylabel("ILI consultation %", color="#d62728")

        ax.set_title("b. Seasonal health burden + ILI", fontweight="bold")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # (c) Temperature-demand relationship
    ax = axes[1, 0]
    if "tmax" in df.columns and "incident_count" in df.columns:
        sample = df[["tmax", "incident_count"]].dropna()
        if len(sample) > 0:
            ax.scatter(sample["tmax"], sample["incident_count"],
                       s=3, alpha=0.15, color=CITY_COLORS["nyc"])
            # LOWESS trend
            try:
                from statsmodels.nonparametric.smoothers_lowess import lowess
                smooth = lowess(sample["incident_count"], sample["tmax"], frac=0.3)
                ax.plot(smooth[:, 0], smooth[:, 1], color="#d62728", linewidth=2,
                        label="LOWESS")
                ax.legend()
            except ImportError:
                pass
            ax.set_xlabel("Max temperature (\u00b0F)")
            ax.set_ylabel("Daily incidents")
    ax.set_title("c. Acute environmental stress", fontweight="bold")

    # (d) COVID disruption and recovery
    ax = axes[1, 1]
    if "incident_count" in df.columns:
        rolling = df.set_index("date")["incident_count"].rolling(30).mean()
        ax.plot(rolling.index, rolling.values, color=CITY_COLORS["nyc"], linewidth=1.5)

        # Shade COVID period
        ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-30"),
                    color="red", alpha=0.1, label="COVID lockdown")
        ax.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2022-06-30"),
                    color="orange", alpha=0.05, label="COVID period")
        ax.legend(fontsize=7)
        ax.set_ylabel("30-day rolling mean")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("d. Pandemic disruption & recovery", fontweight="bold")

    fig.suptitle("NYC: Temporal Signals as Urban Health Indicators",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()

    out = _ensure_output_dir()
    fig.savefig(out / "fig2_temporal_signals.pdf")
    fig.savefig(out / "fig2_temporal_signals.png")
    logger.info(f"Figure 2 saved to {out}")
    return fig


def figure3_sdoh_correlations() -> plt.Figure:
    """Figure 3: SDoH correlations with demand across cities.

    (a) Heatmap of correlations, (b-d) scatter plots for key variables.
    """
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    cities = ["nyc", "sf", "seattle"]
    key_vars = ["poverty_rate", "pct_65_plus", "median_household_income"]
    var_labels = {
        "poverty_rate": "Poverty rate (%)",
        "pct_65_plus": "Population 65+ (%)",
        "median_household_income": "Median income ($)",
    }

    # (a) Heatmap — top row spanning all columns
    ax_heat = fig.add_subplot(gs[0, :])

    all_corr = []
    for city_key in cities:
        paths = city_paths(city_key)
        corr_path = paths["results_dir"] / "analysis" / "sdoh_correlations.csv"
        if corr_path.exists():
            corr_df = pd.read_csv(corr_path)
            corr_df["city"] = city_key
            all_corr.append(corr_df)

    if all_corr:
        combined = pd.concat(all_corr)
        pivot = combined.pivot_table(
            index="variable", columns="city", values="spearman_rho"
        )
        # Reorder columns to match city order
        pivot = pivot[[c for c in cities if c in pivot.columns]]
        pivot.columns = [CITY_NAMES.get(c, c) for c in pivot.columns]

        im = ax_heat.imshow(pivot.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax_heat.set_xticks(range(len(pivot.columns)))
        ax_heat.set_xticklabels(pivot.columns)
        ax_heat.set_yticks(range(len(pivot.index)))
        ax_heat.set_yticklabels(pivot.index, fontsize=8)
        plt.colorbar(im, ax=ax_heat, shrink=0.6, label="Spearman \u03c1")

        # Annotate cells
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    ax_heat.text(j, i, f"{val:.2f}", ha="center", va="center",
                                 fontsize=7, color="white" if abs(val) > 0.5 else "black")

    ax_heat.set_title("a. SDoH correlations with EMS demand rate", fontweight="bold")

    # (b-d) Scatter plots — bottom row
    for idx, var in enumerate(key_vars):
        ax = fig.add_subplot(gs[1, idx])
        for city_key in cities:
            paths = city_paths(city_key)
            merged_path = paths["processed_dir"] / "zcta_ems_acs.parquet"
            if not merged_path.exists():
                continue
            df = pd.read_parquet(merged_path)
            valid = df[[var, "incidents_per_1000"]].dropna()
            if len(valid) > 0:
                ax.scatter(
                    valid[var], valid["incidents_per_1000"],
                    s=15, alpha=0.5, color=CITY_COLORS[city_key],
                    label=CITY_NAMES[city_key],
                )

        ax.set_xlabel(var_labels.get(var, var))
        ax.set_ylabel("Incidents per 1,000" if idx == 0 else "")
        panel_letter = chr(ord("b") + idx)
        ax.set_title(f"{panel_letter}. {var_labels.get(var, var)}", fontweight="bold")
        if idx == 0:
            ax.legend(fontsize=7, markerscale=1.5)

    fig.suptitle("Social Determinants of EMS Demand",
                 fontsize=13, fontweight="bold", y=1.02)

    out = _ensure_output_dir()
    fig.savefig(out / "fig3_sdoh_correlations.pdf")
    fig.savefig(out / "fig3_sdoh_correlations.png")
    logger.info(f"Figure 3 saved to {out}")
    return fig


def figure4_feature_importance() -> plt.Figure:
    """Figure 4: SHAP features grouped by urban health domain."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    nyc_paths = city_paths("nyc")
    model_dir = nyc_paths["results_dir"] / "models"

    # (a) SHAP grouped by urban health domain
    ax = axes[0]
    shap_path = model_dir / "xgboost" / "daily_shap_importance.json"
    if shap_path.exists():
        with open(shap_path) as f:
            shap_imp = json.load(f)

        # Group SHAP values by urban health domain
        group_importance = {}
        for group_name, features in URBAN_HEALTH_GROUPS.items():
            total = sum(shap_imp.get(feat, 0) for feat in features)
            group_importance[group_name] = total

        # Sort and plot
        groups = sorted(group_importance.items(), key=lambda x: x[1], reverse=True)
        names = [g[0] for g in groups]
        values = [g[1] for g in groups]

        colors = plt.cm.Set2(np.linspace(0, 1, len(names)))
        bars = ax.barh(range(len(names)), values, color=colors)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel("Mean |SHAP| (sum of features in group)")
        ax.invert_yaxis()
    ax.set_title("a. XGBoost: Urban health signal domains", fontweight="bold")

    # (b) OLS coefficients — top features
    ax = axes[1]
    coef_path = model_dir / "regression" / "daily_coefficients.csv"
    if coef_path.exists():
        coef_df = pd.read_csv(coef_path)
        # Detect column names (may be 'coef'/'coefficient', 'feature'/'variable')
        coef_col = "coef" if "coef" in coef_df.columns else "coefficient"
        var_col = "feature" if "feature" in coef_df.columns else "variable"
        # Sort by absolute coefficient
        coef_df["abs_coef"] = coef_df[coef_col].abs()
        top = coef_df.nlargest(15, "abs_coef")

        colors = ["#2ca02c" if row["p_value"] < 0.05 else "#d3d3d3"
                  for _, row in top.iterrows()]
        ax.barh(range(len(top)), top[coef_col].values, color=colors)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top[var_col].values, fontsize=8)
        ax.set_xlabel("Standardized coefficient")
        ax.invert_yaxis()
        ax.axvline(0, color="black", linewidth=0.5)

        # Legend for significance
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#2ca02c", label="p < 0.05"),
            Patch(facecolor="#d3d3d3", label="p \u2265 0.05"),
        ]
        ax.legend(handles=legend_elements, fontsize=8)
    ax.set_title("b. OLS: Standardized regression coefficients", fontweight="bold")

    fig.suptitle("Feature Importance Interpreted Through Urban Health Lens (NYC)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()

    out = _ensure_output_dir()
    fig.savefig(out / "fig4_feature_importance.pdf")
    fig.savefig(out / "fig4_feature_importance.png")
    logger.info(f"Figure 4 saved to {out}")
    return fig


def figure5_equity() -> plt.Figure:
    """Figure 5: Spatial equity in demand and forecast accuracy."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    nyc_paths = city_paths("nyc")
    analysis_dir = nyc_paths["results_dir"] / "analysis"

    # (a) Demand by disadvantage quartile
    ax = axes[0]
    demand_path = analysis_dir / "demand_by_disadvantage.csv"
    if demand_path.exists():
        demand = pd.read_csv(demand_path, index_col=0)
        quartiles = demand.index.tolist()
        means = demand["mean"].values

        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(quartiles)))
        ax.bar(range(len(quartiles)), means, color=colors)
        ax.set_xticks(range(len(quartiles)))
        ax.set_xticklabels(quartiles, fontsize=8, rotation=15)
        ax.set_ylabel("Incidents per 1,000")
    ax.set_title("a. Demand rate by\ndisadvantage quartile", fontweight="bold")

    # (b) Disadvantage index vs demand scatter
    ax = axes[1]
    merged_path = nyc_paths["processed_dir"] / "zcta_ems_acs.parquet"
    if merged_path.exists():
        df = pd.read_parquet(merged_path)

        # Reconstruct disadvantage index
        from src.analysis.equity_analysis import DISADVANTAGE_VARS
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA

        avail = [v for v in DISADVANTAGE_VARS if v in df.columns]
        clean = df[["zipcode", "incidents_per_1000"] + avail].dropna()

        if len(clean) > 10 and len(avail) >= 2:
            scaler = StandardScaler()
            X = scaler.fit_transform(clean[avail])
            pca = PCA(n_components=1)
            pc1 = pca.fit_transform(X).flatten()
            if pca.components_[0, avail.index("poverty_rate") if "poverty_rate" in avail else 0] < 0:
                pc1 = -pc1

            ax.scatter(pc1, clean["incidents_per_1000"],
                       s=20, alpha=0.6, color=CITY_COLORS["nyc"])
            # Trend line
            z = np.polyfit(pc1, clean["incidents_per_1000"], 1)
            p = np.poly1d(z)
            x_line = np.linspace(pc1.min(), pc1.max(), 100)
            ax.plot(x_line, p(x_line), color="#d62728", linewidth=2)

            from scipy import stats as sp_stats
            rho, pval = sp_stats.spearmanr(pc1, clean["incidents_per_1000"])
            ax.text(0.05, 0.95, f"\u03c1 = {rho:.3f}\np = {pval:.3f}",
                    transform=ax.transAxes, fontsize=9, va="top",
                    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    ax.set_xlabel("Disadvantage index (PC1)")
    ax.set_ylabel("Incidents per 1,000")
    ax.set_title("b. Disadvantage vs.\nEMS demand", fontweight="bold")

    # (c) Multi-city comparison of Q4/Q1 ratio
    ax = axes[2]
    ratios = {}
    for city_key in ["nyc", "sf", "seattle"]:
        paths = city_paths(city_key)
        test_path = paths["results_dir"] / "analysis" / "demand_disadvantage_test.json"
        if test_path.exists():
            with open(test_path) as f:
                result = json.load(f)
            if result.get("q4_q1_ratio") is not None:
                ratios[CITY_NAMES[city_key]] = result["q4_q1_ratio"]

    if ratios:
        cities_list = list(ratios.keys())
        vals = list(ratios.values())
        colors = [CITY_COLORS.get(k, "#888") for k in
                  ["nyc", "sf", "seattle"][:len(cities_list)]]
        ax.bar(range(len(cities_list)), vals, color=colors)
        ax.set_xticks(range(len(cities_list)))
        ax.set_xticklabels(cities_list, fontsize=9)
        ax.axhline(1.0, color="black", linewidth=0.5, linestyle="--")
        ax.set_ylabel("Q4/Q1 demand ratio")
    ax.set_title("c. Demand disparity\nacross cities", fontweight="bold")

    fig.suptitle("Spatial Equity in EMS Demand (NYC)",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()

    out = _ensure_output_dir()
    fig.savefig(out / "fig5_equity.pdf")
    fig.savefig(out / "fig5_equity.png")
    logger.info(f"Figure 5 saved to {out}")
    return fig


def figure6_health_categories() -> plt.Figure:
    """Figure 6: NYC health category decomposition.

    (a) Per-ZCTA rates by category, (b) Differential SDoH associations.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    nyc_paths = city_paths("nyc")
    analysis_dir = nyc_paths["results_dir"] / "analysis"

    # (a) Per-ZCTA rates distribution by category (box plots)
    ax = axes[0]
    rates_path = analysis_dir / "health_category_rates.csv"
    if rates_path.exists():
        rates = pd.read_csv(rates_path)
        cat_cols = [f"{ct}_per_1000" for ct in HEALTH_CATEGORIES.keys()
                    if f"{ct}_per_1000" in rates.columns]

        if cat_cols:
            data = [rates[col].dropna().values for col in cat_cols]
            labels = [HEALTH_CATEGORIES.get(col.replace("_per_1000", ""), col)
                      for col in cat_cols]
            colors = [HEALTH_CATEGORY_COLORS.get(label, "#888") for label in labels]

            bp = ax.boxplot(
                data, labels=labels, patch_artist=True, vert=True,
                medianprops=dict(color="black", linewidth=1.5),
            )
            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            ax.set_ylabel("Incidents per 1,000 population")
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_title("a. EMS demand by health category\nacross NYC neighborhoods", fontweight="bold")

    # (b) Differential SDoH coefficients
    ax = axes[1]
    comp_path = analysis_dir / "health_category_coefficient_comparison.csv"
    if comp_path.exists():
        coef = pd.read_csv(comp_path, index_col=0)

        # Select key SDoH variables
        key_vars = ["poverty_rate", "pct_65_plus", "pct_minority", "pct_uninsured"]
        available_vars = [v for v in key_vars if v in coef.index]

        if available_vars:
            plot_data = coef.loc[available_vars]
            x = np.arange(len(available_vars))
            width = 0.12
            n_cats = len(plot_data.columns)

            for i, (cat, vals) in enumerate(plot_data.items()):
                color = HEALTH_CATEGORY_COLORS.get(cat, "#888")
                ax.bar(x + i * width - (n_cats - 1) * width / 2, vals,
                       width, label=cat, color=color, alpha=0.8)

            ax.set_xticks(x)
            ax.set_xticklabels(available_vars, fontsize=8, rotation=15)
            ax.set_ylabel("Standardized coefficient")
            ax.axhline(0, color="black", linewidth=0.5)
            ax.legend(fontsize=7, loc="upper right", ncol=2)
    ax.set_title("b. Differential SDoH associations\nby health category", fontweight="bold")

    fig.suptitle("NYC: Health Category Decomposition of EMS Demand",
                 fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()

    out = _ensure_output_dir()
    fig.savefig(out / "fig6_health_categories.pdf")
    fig.savefig(out / "fig6_health_categories.png")
    logger.info(f"Figure 6 saved to {out}")
    return fig


def _load_zcta_geometries(city: str, pattern: str):
    """Load ZCTA shapefile and filter to city pattern."""
    try:
        import geopandas as gpd
    except ImportError:
        return None

    cache_paths = [
        DATA_DIR / "raw" / city / "census" / "tl_2020_us_zcta520.zip",
        DATA_DIR / "raw" / "census" / "tl_2020_us_zcta520.zip",
        DATA_DIR / "raw" / "seattle" / "census" / "tl_2020_us_zcta520.zip",
    ]

    for cache_path in cache_paths:
        if cache_path.exists():
            zcta = gpd.read_file(f"zip://{cache_path}")
            mask = zcta["ZCTA5CE20"].str.match(pattern)
            return zcta[mask].copy()

    logger.warning(f"ZCTA shapefile not found for {city}")
    return None


def generate_all_figures() -> None:
    """Generate all Nature Cities figures."""
    logger.info("Generating Nature Cities figures...")

    figure1_demand_geography()
    figure2_temporal_signals()
    figure3_sdoh_correlations()
    figure4_feature_importance()
    figure5_equity()
    figure6_health_categories()

    logger.info("All figures generated.")


if __name__ == "__main__":
    generate_all_figures()
