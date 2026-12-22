"""
Equity analysis of EMS forecasting accuracy.

Analyses:
1. Disadvantage index construction (composite from ACS variables)
2. Forecast error by neighborhood disadvantage
3. Spatial autocorrelation (Moran's I) for demand and forecast errors
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from config.logging_config import setup_logging
from config.settings import CITY, CITY_CONFIGS, city_paths

logger = setup_logging("analysis.equity_analysis")

# Variables for disadvantage index
DISADVANTAGE_VARS = [
    "poverty_rate",
    "pct_uninsured",
    "unemployment_rate",
    "pct_minority",
]


def analyze_equity(city: str | None = None) -> None:
    """Run equity analysis for a given city."""
    city = city or CITY
    paths = city_paths(city)

    output_dir = paths["results_dir"] / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load merged data ───────────────────────────────────────────
    merged_path = paths["processed_dir"] / "zcta_ems_acs.parquet"
    if not merged_path.exists():
        logger.error(f"Merged data not found at {merged_path}")
        return
    df = pd.read_parquet(merged_path)
    logger.info(f"[{city}] Loaded {len(df)} ZCTAs")

    # ── 1. Construct disadvantage index ────────────────────────────
    logger.info(f"\n[{city}] === Disadvantage Index Construction ===")
    df = _construct_disadvantage_index(df, city, output_dir)

    # ── 2. Demand by disadvantage quartile ─────────────────────────
    logger.info(f"\n[{city}] === Demand by Disadvantage Quartile ===")
    _demand_by_disadvantage(df, city, output_dir)

    # ── 3. Spatial autocorrelation ─────────────────────────────────
    logger.info(f"\n[{city}] === Spatial Autocorrelation ===")
    _spatial_autocorrelation(df, city, output_dir)

    logger.info(f"\n[{city}] Equity analysis complete. Results in {output_dir}")


def _construct_disadvantage_index(
    df: pd.DataFrame, city: str, output_dir
) -> pd.DataFrame:
    """Construct a composite disadvantage index from ACS variables.

    Uses PCA on standardized disadvantage indicators. The first principal
    component captures the common axis of social disadvantage.
    Falls back to z-score average if PCA fails.
    """
    available = [v for v in DISADVANTAGE_VARS if v in df.columns]
    if len(available) < 2:
        logger.warning(f"Only {len(available)} disadvantage vars available — using z-score")
        available_data = df[available].dropna()
        if len(available) == 1:
            df["disadvantage_index"] = (
                df[available[0]] - df[available[0]].mean()
            ) / df[available[0]].std()
            df["disadvantage_quartile"] = pd.qcut(
                df["disadvantage_index"], q=4, labels=["Q1 (least)", "Q2", "Q3", "Q4 (most)"]
            )
        return df

    clean_mask = df[available].notna().all(axis=1)
    clean = df[clean_mask].copy()

    if len(clean) < 10:
        logger.warning(f"Only {len(clean)} complete cases — insufficient for PCA")
        return df

    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(clean[available])

    # PCA
    pca = PCA(n_components=1)
    pc1 = pca.fit_transform(X_scaled).flatten()

    # Ensure higher index = more disadvantaged (poverty should load positive)
    pov_idx = available.index("poverty_rate") if "poverty_rate" in available else 0
    if pca.components_[0, pov_idx] < 0:
        pc1 = -pc1
        pca.components_[0] = -pca.components_[0]

    clean["disadvantage_index"] = pc1
    clean["disadvantage_quartile"] = pd.qcut(
        pc1, q=4, labels=["Q1 (least)", "Q2", "Q3", "Q4 (most)"]
    )

    # Merge back
    df = df.merge(
        clean[["zipcode", "disadvantage_index", "disadvantage_quartile"]],
        on="zipcode",
        how="left",
    )

    # Log PCA results
    loadings = pd.DataFrame({
        "variable": available,
        "loading": pca.components_[0],
    }).sort_values("loading", ascending=False)

    logger.info(f"PCA variance explained: {pca.explained_variance_ratio_[0]:.3f}")
    logger.info(f"Loadings:")
    for _, row in loadings.iterrows():
        logger.info(f"  {row['variable']:25s}: {row['loading']:+.3f}")

    loadings.to_csv(output_dir / "disadvantage_index_loadings.csv", index=False)

    pca_results = {
        "city": city,
        "n_zctas": len(clean),
        "variance_explained": round(float(pca.explained_variance_ratio_[0]), 4),
        "variables_used": available,
        "loadings": {
            row["variable"]: round(float(row["loading"]), 4)
            for _, row in loadings.iterrows()
        },
    }
    with open(output_dir / "disadvantage_index_pca.json", "w") as f:
        json.dump(pca_results, f, indent=2)

    return df


def _demand_by_disadvantage(df: pd.DataFrame, city: str, output_dir) -> None:
    """Analyze demand patterns across disadvantage quartiles."""
    if "disadvantage_quartile" not in df.columns:
        logger.warning("No disadvantage quartile — skipping")
        return

    target = "incidents_per_1000"
    grouped = df.groupby("disadvantage_quartile", observed=True)[target]

    summary = grouped.agg(["count", "mean", "median", "std"]).round(2)
    summary.to_csv(output_dir / "demand_by_disadvantage.csv")

    logger.info(f"Demand rate (per 1,000) by disadvantage quartile:")
    logger.info(f"\n{summary.to_string()}")

    # Statistical test: Kruskal-Wallis (non-parametric ANOVA)
    quartile_groups = [
        group[target].dropna().values
        for _, group in df.groupby("disadvantage_quartile", observed=True)
    ]
    quartile_groups = [g for g in quartile_groups if len(g) > 0]

    if len(quartile_groups) >= 2:
        h_stat, p_value = stats.kruskal(*quartile_groups)
        logger.info(f"Kruskal-Wallis test: H={h_stat:.3f}, p={p_value:.4f}")

        # Effect size: ratio of Q4 to Q1 median
        q1_med = grouped.get_group("Q1 (least)").median() if "Q1 (least)" in grouped.groups else np.nan
        q4_med = grouped.get_group("Q4 (most)").median() if "Q4 (most)" in grouped.groups else np.nan
        if q1_med > 0:
            ratio = q4_med / q1_med
            logger.info(f"Q4/Q1 demand ratio: {ratio:.2f}x")

        test_results = {
            "city": city,
            "kruskal_h": round(float(h_stat), 3),
            "kruskal_p": float(p_value),
            "q1_median": round(float(q1_med), 2) if not np.isnan(q1_med) else None,
            "q4_median": round(float(q4_med), 2) if not np.isnan(q4_med) else None,
            "q4_q1_ratio": round(float(ratio), 2) if q1_med > 0 else None,
        }
        with open(output_dir / "demand_disadvantage_test.json", "w") as f:
            json.dump(test_results, f, indent=2)

    # Correlation between disadvantage index and demand
    valid = df[["disadvantage_index", target]].dropna()
    if len(valid) > 5:
        rho, p = stats.spearmanr(valid["disadvantage_index"], valid[target])
        logger.info(f"Disadvantage index vs demand: Spearman rho={rho:.4f} (p={p:.4f})")


def _spatial_autocorrelation(df: pd.DataFrame, city: str, output_dir) -> None:
    """Compute Moran's I for demand rates using ZCTA contiguity weights.

    Requires libpysal and esda. Gracefully skips if not installed.
    """
    try:
        import geopandas as gpd
        from esda.moran import Moran
        from libpysal.weights import Queen
    except ImportError:
        logger.warning(
            "libpysal/esda not installed — skipping spatial autocorrelation. "
            "Install with: pip install libpysal esda"
        )
        return

    # We need ZCTA geometries. Load from cached shapefile.
    from config.settings import ZCTA_PATTERNS, DATA_DIR

    pattern = ZCTA_PATTERNS.get(city)
    if not pattern:
        logger.warning(f"No ZCTA pattern for {city}")
        return

    # Try to find cached shapefile
    cache_paths = [
        DATA_DIR / "raw" / city / "census" / "tl_2020_us_zcta520.zip",
        DATA_DIR / "raw" / "census" / "tl_2020_us_zcta520.zip",
        DATA_DIR / "raw" / "seattle" / "census" / "tl_2020_us_zcta520.zip",
    ]

    zcta_gdf = None
    for cache_path in cache_paths:
        if cache_path.exists():
            import re as re_mod
            all_zcta = gpd.read_file(f"zip://{cache_path}")
            mask = all_zcta["ZCTA5CE20"].str.match(pattern)
            zcta_gdf = all_zcta[mask].copy()
            break

    if zcta_gdf is None or len(zcta_gdf) == 0:
        logger.warning("Could not load ZCTA geometries — skipping Moran's I")
        return

    # Merge demand data
    merged = zcta_gdf.merge(
        df[["zipcode", "incidents_per_1000", "disadvantage_index"]].dropna(),
        left_on="ZCTA5CE20",
        right_on="zipcode",
        how="inner",
    )

    if len(merged) < 10:
        logger.warning(f"Only {len(merged)} ZCTAs with geometry — skipping Moran's I")
        return

    # Queen contiguity weights
    w = Queen.from_dataframe(merged)
    w.transform = "r"  # Row-standardize

    # Moran's I for demand rate
    moran_demand = Moran(merged["incidents_per_1000"].values, w)

    results = {
        "city": city,
        "n_zctas": len(merged),
        "demand_morans_i": round(float(moran_demand.I), 4),
        "demand_p_value": float(moran_demand.p_sim),
        "demand_z_score": round(float(moran_demand.z_sim), 4),
    }

    logger.info(f"Demand rate Moran's I = {moran_demand.I:.4f} (p = {moran_demand.p_sim:.4f})")

    # Moran's I for disadvantage index
    if "disadvantage_index" in merged.columns:
        valid = merged["disadvantage_index"].notna()
        if valid.sum() > 10:
            w_sub = Queen.from_dataframe(merged[valid])
            w_sub.transform = "r"
            moran_disadv = Moran(merged.loc[valid, "disadvantage_index"].values, w_sub)
            results["disadvantage_morans_i"] = round(float(moran_disadv.I), 4)
            results["disadvantage_p_value"] = float(moran_disadv.p_sim)
            logger.info(
                f"Disadvantage index Moran's I = {moran_disadv.I:.4f} "
                f"(p = {moran_disadv.p_sim:.4f})"
            )

    with open(output_dir / "spatial_autocorrelation.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Equity analysis of EMS forecasting")
    parser.add_argument("--city", default=CITY, choices=list(CITY_CONFIGS))
    args = parser.parse_args()
    analyze_equity(args.city)
