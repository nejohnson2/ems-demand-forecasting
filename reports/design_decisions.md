# Multi-City EMS Demand Forecasting: Design Decisions

This document records all design decisions made during the development of the multi-city EMS incident forecasting system. It covers data source selection, processing choices, severity mappings, geography strategy, feature engineering, and modeling architecture.

---

## 1. City Selection

### Decision
Extend the original NYC-only pipeline to include **San Francisco** and **Los Angeles** as comparison cities.

### Rationale
A literature review of publicly available EMS datasets worldwide identified these as the two closest comparables to the FDNY dataset in terms of:

- **Incident-level granularity** (not aggregated monthly counts)
- **Response time timestamps** (dispatch, on-scene, etc.)
- **Multi-year historical coverage**
- **Public downloadability** (no data request process required)

### Alternatives Considered

| Dataset | City/Region | Records | Years | Why Not Selected |
|---------|------------|---------|-------|-----------------|
| NEMSIS | US National | 60M/yr | 2009–2024 | National aggregate, de-identified — no city-level geolocation. Requires data request. |
| Toronto Paramedic Services | Toronto | 1.2M | 2012–2016 | Only 5 years, no response times in public release, not updated since 2016. |
| Seattle Fire 911 | Seattle | ~750K | ~2010–present | Too small (~750K total vs. FDNY's 28.7M). |
| Cincinnati Fire CAD | Cincinnati | ~290K | Multi-year | Very small. |
| Ambulance Victoria | Melbourne | Unknown | 2011–2019 | Likely aggregated counts, not incident-level. |
| London Ambulance Service | London | Aggregated | 2007–2018 | Monthly borough-level counts only, not incident-level. |
| NHS England | National | Unknown | Ongoing | Requires NHS data access agreements. |

### Final Dataset Comparison

| Attribute | NYC (FDNY) | San Francisco | Los Angeles |
|-----------|-----------|---------------|-------------|
| Source | NYC Open Data | DataSF (Socrata) | LA Open Data (Socrata) |
| Dataset ID | `76xm-jjuj` | `nuek-vuh3` | `n44u-wxe4` |
| Raw rows | 28.7M | 7.26M | 8.57M |
| Row granularity | Incident-level (1 row = 1 incident) | Unit-level (1 row = 1 responding unit) | Unit-level (1 row = 1 responding unit) |
| Time period | Jan 2005 – Aug 2025 (20.7 years) | Apr 2000 – Mar 2026 (25+ years) | 2016 – 2025 (~9 years) |
| EMS-only rows (after filtering) | 28.7M (all are EMS) | ~4.8M (66% of total are "Medical Incident") | ~7.17M (84% of total are `ppe_level=EMS`) |
| Est. incident-level rows (after dedup) | 28.7M | ~1.8M | ~3–4M |
| Update frequency | Real-time | Daily automated pipeline | Quarterly |
| Timestamp format | `MM/DD/YYYY HH:MM:SS AM/PM` (local) | `MM/DD/YYYY HH:MM:SS AM/PM` (local) | `MM/DD/YYYY HH:MM:SS AM/PM` (GMT) |
| Timezone | America/New_York | America/Los_Angeles | GMT (requires conversion to America/Los_Angeles) |

---

## 2. Data Filtering: EMS-Only Incidents

### Decision
Each city's raw data contains non-EMS records. We filter to medical/EMS incidents only before any analysis.

### NYC (FDNY)
- **No filtering needed.** The FDNY dataset (`EMS Incident Dispatch Data`) is exclusively EMS incidents — every row is a medical response. There are no fire, hazmat, or police records in this dataset.

### San Francisco
- **Filter:** `call_type == "Medical Incident"` (retains ~66% of rows)
- **Excluded call types (34 total, 34% of data):**
  - Structure Fire / Smoke in Building (775K rows)
  - Alarms (844K)
  - Traffic Collision (286K)
  - Outside Fire (101K)
  - Water Rescue (39K)
  - Gas Leak (37K)
  - Vehicle Fire (31K)
  - Electrical Hazard (26K)
  - Elevator/Escalator Rescue (21K)
  - And 25 other non-medical types (HazMat, Industrial Accidents, etc.)
- **Rationale:** The SF dataset combines fire and EMS in a single table. "Medical Incident" is the call type that corresponds to EMS ambulance responses. Traffic Collision is excluded because it often involves fire apparatus response rather than pure EMS, and the FDNY dataset has a separate `MVAINJ` call type that specifically captures motor vehicle injuries — these are different classification systems that would conflate fire and EMS response patterns if merged.

### Los Angeles
- **Filter:** `ppe_level == "EMS"` (retains ~84% of rows)
- **Excluded:** `ppe_level == "Non-EMS"` (1.38M rows, ~16%) and `Unspecified` (27K rows)
- **Rationale:** The LAFD dataset splits incidents by PPE (Personal Protective Equipment) level. "EMS" requires minimum PPE and a 60-second turnout time standard. "Non-EMS" requires full PPE (structure fires, hazmat, etc.) with an 80-second turnout standard. This is a clean separation of medical vs. non-medical calls.

---

## 3. Unit-Level to Incident-Level Deduplication

### Decision
Aggregate SF and LA data from unit-level (one row per responding unit) to incident-level (one row per unique incident).

### NYC
- **No deduplication needed.** Each row in the FDNY dataset represents one unique incident (`CAD_INCIDENT_ID`). Multiple units responding to the same call are already pre-aggregated.

### San Francisco
- **Group by:** `Call Number` (unique per incident)
- **Aggregation rules:**
  - `incident_datetime` → `min(Received DtTm)` — earliest time the call was received
  - `first_assignment_datetime` → `min(Dispatch DtTm)` — first unit dispatched
  - `first_on_scene_datetime` → `min(On Scene DtTm)` — first unit arriving
  - `incident_close_datetime` → `max(Available DtTm)` — last unit clearing the scene
  - `call_type_group`, `priority`, `disposition` → `first()` (same for all units on same call)
  - `station_area`, `neighborhood`, `battalion` → `first()` (geography of incident, not unit)
  - `als_unit` → `any()` (True if any responding unit was ALS-capable)
  - `unit_count` → `count()` (number of units that responded)
- **Expected reduction:** ~4.8M unit-level rows → ~1.8M incident-level rows (~2.7 units per medical call on average)

### Los Angeles
- **Group by:** `Randomized Incident Number` (unique per incident)
- **Aggregation rules:**
  - `incident_datetime` → `min(Incident Creation Time GMT)` — earliest creation time
  - `first_assignment_datetime` → `min(Time of Dispatch GMT)` — first unit dispatched
  - `first_on_scene_datetime` → `min(On Scene Time GMT)` — first unit arriving
  - `incident_close_datetime` → `NULL` (not available in LA dataset)
  - `emergency_dispatch_code`, `first_in_district` → `first()`
  - `unit_count` → `count()`
- **Expected reduction:** ~7.17M unit-level EMS rows → ~3–4M incident-level rows

---

## 4. Severity / Life-Threatening Classification

### Decision
Create a unified binary `is_life_threatening` column across all three cities, mapped from each city's native severity system.

### NYC (FDNY)
- **Source field:** `INITIAL_SEVERITY_LEVEL_CODE` (values 1–9)
- **Mapping:**
  - Severity 1, 2, 3 → `is_life_threatening = True`
  - Severity 4–9 → `is_life_threatening = False`
- **Rationale:** In the NYC EMS system, severity codes 1–3 represent life-saving emergencies requiring immediate paramedic response with lights and sirens. Codes 4+ are lower-acuity calls.

### San Francisco
- **Source field:** `Call Type Group` (4 values in full dataset)
  - `Potentially Life-Threatening`: 2.16M rows (across all call types)
  - `Non Life-threatening`: 1.04M rows
  - `Alarm`: 1.04M rows
  - `Fire`: 188K rows
- **After filtering to Medical Incidents only**, the relevant groups are:
  - `Potentially Life-Threatening` → `is_life_threatening = True`
  - `Non Life-threatening` → `is_life_threatening = False`
- **Validation against priority codes:**
  - Priority `3` and `E` = Code 3 (lights and sirens, paramedic response required) — aligns with "Potentially Life-Threatening"
  - Priority `2` = Code 2 (no lights and sirens) — aligns with "Non Life-threatening"
- **Context:** Code 3 life-threatening dispatches make up ~60% of SF EMS calls. A smaller subset (~3%) are classified as "Code 3 Life-Threatening (LT)" — the most critical cases (cardiac arrest, obstructed airway, acute allergic reactions). Our binary flag captures the broader Code 3 category, analogous to FDNY severity 1–3.

### Los Angeles
- **Source field:** `Emergency Dispatch Code` (2 values)
  - `Emergency`: 6.87M rows (96%)
  - `Non-Emergency`: 298K rows (4%)
- **Mapping:**
  - `Emergency` → `is_life_threatening = True`
  - `Non-Emergency` → `is_life_threatening = False`
- **Limitation:** LA's binary Emergency/Non-Emergency is less granular than NYC's 9-level or SF's priority system. The "Emergency" category is likely broader than the "life-threatening" classification in NYC and SF, meaning LA will show a higher proportion of life-threatening incidents. This is a known limitation — the LA data does not expose the MPDS (Medical Priority Dispatch System) determinant codes (Alpha through Echo) that would enable a more precise mapping.

### Cross-City Comparability Note
The `is_life_threatening` flag is an approximation across different dispatch classification systems. Direct comparison of life-threatening rates across cities should be done with caution:

| City | Expected Life-Threatening % | Classification Granularity |
|------|---------------------------|---------------------------|
| NYC | ~40–50% | 9-level severity scale |
| SF | ~55–65% | 4-group call type + 3-level priority |
| LA | ~96% | Binary Emergency/Non-Emergency only |

The LA proportion is inflated because "Emergency" encompasses a broader range of acuity levels than what NYC and SF classify as life-threatening.

---

## 5. Response Time Computation

### Decision
Compute three response time metrics (in seconds) from timestamp differences, using a consistent definition across cities.

| Metric | Definition | NYC Source | SF Source | LA Source |
|--------|-----------|-----------|-----------|-----------|
| `dispatch_response_seconds` | Time from call receipt to first unit dispatched | `DISPATCH_RESPONSE_SECONDS_QY` (pre-computed) | `Dispatch DtTm` − `Received DtTm` | `Time of Dispatch GMT` − `Incident Creation Time GMT` |
| `incident_response_seconds` | Time from call receipt to first unit on scene | `INCIDENT_RESPONSE_SECONDS_QY` (pre-computed) | `On Scene DtTm` − `Received DtTm` | `On Scene Time GMT` − `Incident Creation Time GMT` |
| `incident_travel_seconds` | Travel time only (dispatch to on-scene) | `INCIDENT_TRAVEL_TM_SECONDS_QY` (pre-computed) | `On Scene DtTm` − `Dispatch DtTm` | `On Scene Time GMT` − `En Route Time GMT` |

### Notes
- **NYC** provides pre-computed response times plus validity flags (`VALID_DISPATCH_RSPNS_TIME_INDC`, `VALID_INCIDENT_RSPNS_TIME_INDC`). We use these flags to exclude invalid response times from aggregated metrics.
- **SF and LA** require computing response times from timestamp differences. We add synthetic validity flags (`valid_dispatch_time`, `valid_incident_time`) that check for non-null and non-negative values.
- **LA timestamps are in GMT** and must be converted to `America/Los_Angeles` local time before any time-of-day analysis. The conversion handles DST transitions via Polars' `dt.convert_time_zone()`. Response time durations are timezone-invariant (a difference of two GMT timestamps equals the same difference in local time).

---

## 6. Geography Strategy

### Decision
Use a two-level geography hierarchy per city: a **fine-grained prediction level** for the hourly model and a **coarse region** included as a categorical feature.

| City | Prediction Level (`geography_col`) | Cardinality | Region Feature (`geography_region_col`) | Region Cardinality | Avg incidents/hr/area |
|------|-------------------------------------|-------------|----------------------------------------|-------------------|----------------------|
| NYC | `dispatch_area` (B1, K4, M3, ...) | 31 valid | `borough` (MANHATTAN, BRONX, ...) | 5 | ~4.0 |
| SF | `station_area` | ~40 (TBD from data) | `battalion` | ~10 (TBD) | TBD |
| LA | `first_in_district` | TBD from data | None | — | TBD |

### NYC Dispatch Areas
The FDNY dataset contains both `BOROUGH` (5 values) and `INCIDENT_DISPATCH_AREA` (44 raw values, 31 with >10K incidents). Dispatch areas map cleanly to boroughs:

- **B1–B5** → Bronx (5 areas)
- **K1–K7** → Brooklyn (7 areas)
- **M1–M9** → Manhattan (9 areas)
- **Q1–Q7** → Queens (7 areas)
- **S1–S3** → Staten Island (3 areas)

The remaining 13 codes (X3, X4, PD, BO, C1, C2, T1, T2, MO, etc.) have negligible counts (<20 incidents each) and are filtered out as data errors.

### Why Dispatch Area Instead of Borough
- **More granular predictions:** 31 areas vs. 5 boroughs allows finer-grained resource allocation decisions.
- **Better comparability:** SF has ~40 station areas and LA has multiple districts. Using dispatch areas brings NYC's geography cardinality in line with the other cities.
- **Borough is still used:** It's included as a categorical feature in the hourly model, so the model can learn shared borough-level patterns while predicting at the finer grain.

### Filtering Rule
For the hourly model, geography units with <1,000 total incidents are excluded to avoid extremely sparse time series that would degrade model performance.

---

## 7. Temporal Coverage and Split Strategy

### Decision
Keep maximum available history per city. Use a fixed temporal split with the same val/test boundaries across all cities.

| City | Data Start | Data End | History Length | Hourly Model Start |
|------|-----------|---------|----------------|-------------------|
| NYC | 2005-01-01 | 2025-08-31 | 20.7 years | 2015-01-01 (borough/dispatch_area null before this) |
| SF | 2003-01-01 | 2025-08-31 | 22.7 years | 2003-01-01 (geography available from start) |
| LA | 2016-01-01 | 2025-08-31 | 9.7 years | 2016-01-01 |

### Train/Validation/Test Split (Same for All Cities)

| Set | Date Range | Purpose |
|-----|-----------|---------|
| Train | Data start → 2023-08-31 | Model fitting |
| Validation | 2023-09-01 → 2024-08-31 | Hyperparameter tuning, early stopping |
| Test | 2024-09-01 → 2025-08-31 | Final held-out evaluation |

### Implications
- **NYC daily** training set: ~6,800 days (18.7 years)
- **SF daily** training set: ~7,550 days (20.7 years)
- **LA daily** training set: ~2,800 days (7.7 years) — significantly smaller
- LA's shorter history may disadvantage deep learning models (LSTM, TFT) that benefit from large training sets. This mirrors the finding from the NYC-only experiments where simple models (XGBoost, OLS) outperformed deep learning on the daily granularity (~4,500 training samples).

---

## 8. External Data Integration

### Weather Data

| Component | Source | NYC Station | SF Station | LA Station |
|-----------|--------|-------------|------------|------------|
| Hourly | NOAA ISD-Lite | 725053-94728 (Central Park) | 724940-23234 (SFO) | 722950-23174 (LAX) |
| Daily | NOAA GHCN-Daily | USW00094728 (Central Park) | USW00023234 (SFO) | USW00023174 (LAX) |

- All cities use the same ISD-Lite and GHCN-Daily processing logic.
- Station selection prioritized proximity to the urban core and data completeness. Airport stations (SFO, LAX) have reliable long-term records. Central Park is the canonical NYC weather station.

### Flu Data (CDC ILINet)

| City | CDC Region | Region Code |
|------|-----------|-------------|
| NYC | HHS Region 2 (New York) | `ny` |
| SF | HHS Region 9 (California) | `ca` |
| LA | HHS Region 9 (California) | `ca` |

- SF and LA share the same California-level ILI signal.
- ILI data is available from ~2010, forward-filled from weekly to daily, and lagged by 7 days to simulate reporting delay.

### Holidays

| Type | Application |
|------|------------|
| US Federal holidays | All cities (via Python `holidays` package) |
| NYC-specific | NYC Marathon (1st Sunday Nov), Puerto Rican Day Parade (2nd Sunday Jun), NYC Pride March (last Sunday Jun), New Year's Eve |
| SF-specific | Bay to Breakers (3rd Sunday May), SF Pride (last Sunday Jun), Fleet Week (2nd Saturday Oct), New Year's Eve |
| LA-specific | Rose Parade (Jan 1), New Year's Eve |

---

## 9. Modeling Architecture

### Decision
Separate models per city, identical pipeline code. No unified cross-city model.

### Rationale
- Each city has different base demand levels, geography structures, and data volumes.
- A unified model with `city` as a feature would conflate city-specific seasonality patterns (e.g., NYC has snow-driven demand spikes; LA does not).
- Separate models allow clean per-city evaluation and interpretation.
- The shared pipeline code ensures methodological consistency across cities.

### Model Suite (Same 5 × 2 = 10 Models Per City)

| Model | Type | Daily Citywide | Hourly by Geography |
|-------|------|---------------|-------------------|
| XGBoost | Gradient boosting | ✓ | ✓ (global, geography as feature) |
| OLS + Lasso | Linear regression | ✓ | ✓ (global) |
| Prophet | Additive time series | ✓ | ✓ (per geography unit) |
| LSTM | Recurrent neural net | ✓ | ✓ (global) |
| TFT | Temporal Fusion Transformer | ✓ | ✓ (global) |

### Hourly Model: Global with Geography Features
The hourly model trains a single model across all geography units within a city, with:
- `geography_col` (dispatch_area / station_area / first_in_district) as `geo_cat` — a categorical feature
- `geography_region_col` (borough / battalion) as `region_cat` — a coarse-level categorical feature (where available)

This is more data-efficient than per-geography models and allows the model to learn shared temporal patterns while adjusting for geography-specific baselines.

**Exception:** Prophet trains one model per geography unit (it cannot natively handle a global multi-series setup).

---

## 10. Feature Engineering

### Decision
Same feature schema across all cities, with city-specific parameterization.

### Feature Categories (Daily Citywide: ~73 features)

| Category | Features | City Variation |
|----------|---------|----------------|
| Calendar | day_of_week, month, quarter, is_weekend, Fourier (annual, weekly) | None |
| Holidays | is_holiday, is_federal_holiday, is_city_event, is_holiday_eve, is_day_after_holiday | City-specific events |
| Weather | tmax, tmin, tavg, prcp, snow, snwd, awnd, temp_range, is_rain, is_snow | Different station per city |
| Lags | lag_1, lag_2, lag_3, lag_7, lag_14, lag_28, lag_365 | None |
| Rolling | rolling_mean/std 7d/14d/30d, expanding_mean | None |
| Flu | ili_pct_lag7, num_ili_lag7 | NY vs CA region |
| Lunar | is_full_moon | None |
| Daylight | daylight_hours | City lat/lon |
| COVID | is_covid_lockdown, is_covid_period | City-specific lockdown dates |
| Trend | years_since_start | City-specific data_start |
| NYC-only | severity_1–9_count, calltype_sick/injury/..._count, borough counts | Only available for NYC |

### Feature Categories (Hourly by Geography: ~57 features)
Same as daily plus:
- `hour_of_day` and daily Fourier terms
- Hourly weather (ISD-Lite: air_temp, dew_point, etc.) instead of daily GHCN
- Lags at hourly resolution: 1h, 24h, 48h, 168h (computed `.over(geography_col)`)
- Rolling stats at 24h, 168h windows (computed `.over(geography_col)`)
- `is_daylight` boolean per hour (using city-specific lat/lon and timezone)
- `geo_cat` (categorical encoding of geography unit)
- `region_cat` (categorical encoding of coarse region, where available)

---

## 11. Directory Structure

### Decision
Organize all data by city subdirectory. Each city has an independent data tree.

```
data/
├── raw/
│   ├── nyc/
│   │   ├── ems/ems_incident_dispatch.csv          (~8.4 GB)
│   │   ├── weather/isd_lite/725053-94728-*.txt
│   │   ├── weather/ghcn_daily/USW00094728.csv
│   │   ├── flu/ili_weekly_ny.csv
│   │   └── holidays/holidays.csv
│   ├── sf/
│   │   ├── ems/sf_fire_calls.csv                  (~2 GB est.)
│   │   ├── weather/isd_lite/724940-23234-*.txt
│   │   ├── weather/ghcn_daily/USW00023234.csv
│   │   ├── flu/ili_weekly_ca.csv
│   │   └── holidays/holidays.csv
│   └── la/
│       ├── ems/lafd_response_metrics.csv           (~1.5 GB est.)
│       ├── weather/isd_lite/722950-23174-*.txt
│       ├── weather/ghcn_daily/USW00023174.csv
│       ├── flu/ili_weekly_ca.csv
│       └── holidays/holidays.csv
├── interim/
│   ├── nyc/
│   │   ├── ems_cleaned.parquet
│   │   ├── weather_hourly.parquet
│   │   └── weather_daily.parquet
│   ├── sf/
│   │   ├── sf_ems_cleaned.parquet
│   │   ├── weather_hourly.parquet
│   │   └── weather_daily.parquet
│   └── la/
│       ├── la_ems_cleaned.parquet
│       ├── weather_hourly.parquet
│       └── weather_daily.parquet
├── processed/
│   ├── nyc/
│   │   ├── ts_daily_citywide.parquet
│   │   ├── ts_hourly_geo.parquet
│   │   ├── features_daily_citywide.parquet
│   │   └── features_hourly_geo.parquet
│   ├── sf/  (same structure)
│   └── la/  (same structure)
```

---

## 12. Known Limitations and Open Questions

1. **LA has no call type taxonomy.** Only Emergency/Non-Emergency dispatch codes are available. Aggregation columns like `calltype_sick_count` (NYC-specific) do not exist for LA or SF.

2. **LA has no incident close time.** Any features derived from incident duration (time from creation to close) will be null for LA.

3. **LA's 9-year history is short.** The training set (~2,800 daily samples) is much smaller than NYC's (6,800) or SF's (7,550). Deep learning models may underperform.

4. **SF geography cardinality is high.** ~40 station areas × 24 hours creates many sparse cells. If data is too sparse after download, station areas may need to be grouped into larger regions.

5. **LA's Emergency/Non-Emergency classification inflates "life-threatening" rates.** The ~96% Emergency rate in LA is not comparable to the ~40–50% in NYC or ~55–65% in SF. Cross-city severity comparison should be limited to binary-adjusted models or excluded from direct comparison.

6. **SF "Medical Incident" excludes traffic collisions.** NYC's `MVAINJ` (Motor Vehicle Injury) call type is included in its EMS dataset. SF's traffic collisions are excluded because they fall under a separate call type that mixes fire and EMS response. This creates a minor systematic difference in what counts as an "EMS incident" between the two cities.

7. **COVID lockdown dates differ by city.** NYC's shelter-in-place began March 15, 2020; SF's began March 16; LA's began March 19. The COVID flags in the feature matrix use city-specific dates.

8. **Weather station representativeness.** SFO and LAX are airport stations that may not perfectly represent conditions in the urban core. Central Park is more representative of Manhattan but less so for outer boroughs. All three are standard meteorological reference stations with the most complete long-term records.
