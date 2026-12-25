# Short-Term Forecasting of Unaccompanied Children Care Load, Placement Discharges, and Net Operational Pressure

**Prepared:** December 24, 2026  
**Data Span:** January 12, 2023 – December 21, 2025 (`720` reported records across `1,075` calendar days)  
**Scope:** Aggregate operational capacity planning only; not applicable to decisions about any individual child.

---

## Abstract

Daily administrative records from the U.S. Department of Health and Human Services (HHS) Unaccompanied Alien Children (UAC) program provide visibility into custody levels and daily movements between U.S. Customs and Border Protection (CBP) and HHS care, yet lack short-term forecasts, placement demand projections, and calibrated early-warning thresholds. Using `720` reported daily records spanning January 12, 2023 to December 21, 2025, this study develops and validates a reproducible forecasting pipeline across three targets: HHS care load (`1`, `7`, `14`, and `28` calendar days), recorded discharge placements (`7` and `14` days), and net operational pressure (`transfers - discharges` over `7` and `14` days).

We compare seven model specifications—naive persistence, 7-day and 14-day moving averages, missing-data-aware seasonal ARIMA (`SARIMAX`), damped-trend Exponential Smoothing, Random Forest, and Gradient Boosting—using strictly causal features, expanding-window walk-forward validation (`2024-01-01` to `2025-08-31`), and an untouched four-month holdout (`2025-09-01` to `2025-12-21`). Across walk-forward validation, statistical time-series models (`SARIMA` and `Exponential Smoothing`) outperform machine-learning tree ensembles at horizons of `7–28` days when historical census regimes shift (`11,516` peak in December 2023 to `1,972–2,484` in late 2025), whereas Random Forest yields the lowest 1-day care-load error (`MAE = 40.17` vs. `55.75` naive, `+27.95%` skill). On the frozen untouched holdout, selected models exceed the 10% improvement target over naive persistence by `+41.27%` at 7 days (`MAE = 19.34` vs. `32.93`) and `+51.87%` at 14 days (`MAE = 31.95` vs. `66.38`). Because empirical prediction intervals pool residuals from high-volatility 2024 periods into a calm late-2025 regime, empirical 80% coverage reaches `81.0%–96.2%` in walk-forward evaluation and `100.0%` on the holdout—a conservative upper bound documented transparently in both this paper and the accompanying dashboard.

---

## 1. Introduction and Operational Context

Short-term visibility into the number of children in HHS care is essential for shelter bed allocation, clinical and healthcare staffing, and placement case management. Without forward-looking estimates, shelter capacity adjustments are reactive, increasing the risk of facility strain during rising census periods or inefficient resource allocation during declines.

Three practical operational questions motivate this work:
1. **Care load outlook:** How many children are expected to be in HHS care over the next `1` to `28` calendar days, and with what empirical uncertainty?
2. **Placement capacity:** What daily volume of recorded discharges (placements out of HHS care) is expected over the next `7` and `14` days?
3. **System pressure and early warning:** Is the net daily flow (`transfers - discharges`) rising, steady, or falling, and what is the probability of exceeding a planner-specified capacity threshold?

Throughout this paper and the companion application, **discharges represent recorded placements out of HHS care rather than total unmet placement demand**. All analyses use aggregate program counts exclusively.

---

## 2. Data Profile and Quality Audit

The raw dataset (`HHS_Unaccompanied_Alien_Children_Program.csv`) contains `1,170` rows: `720` reported records and `450` completely blank trailing rows, ordered newest first with comma-formatted counts (e.g., `"2,484"`). After ingestion validation and ascending date sorting, all `720` reported rows contain complete non-negative integers with `0` duplicate dates and `0` rows where recorded discharges exceed HHS care load.

### 2.1 Irregular Reporting Cadence

Aligning the `720` reported observations onto a contiguous daily calendar (`2023-01-12` to `2025-12-21`, `1,075` days) reveals `355` unreported calendar days (`66.98%` coverage). Reporting occurs almost exclusively Sunday through Thursday:
- **By weekday:** Tuesday (`149`), Thursday (`147`), Wednesday (`147`), Monday (`145`), Sunday (`130`), Friday (`2`: `2024-09-13` and `2025-04-11`), and Saturday (`0`).
- **Inter-report gap distribution:** `558` consecutive 1-day intervals, `122` 3-day weekend intervals (Thursday to Sunday), `23` 4-day gaps, `10` 2-day gaps, and `6` gaps of `5–10` days.

### 2.2 Anomalies and Flow-to-Census Non-Reconciliation

Two structural properties govern modeling choices:
1. **Transfers exceeding CBP custody stock:** Exactly `86` reported rows (`43` in 2023, `31` in 2024, `12` in 2025) record `transfers > cbp_load`. Because `cbp_load` represents an end-of-day or point-in-time snapshot while `transfers` is a daily flow, these rows are flagged rather than modified.
2. **Stock-flow discrepancy:** Across the `558` consecutive 1-day report pairs, the observed census change `hhs_load[t] - hhs_load[t-1]` frequently diverges from reported net flow `transfers[t] - discharges[t]`. Agreement within `±5` children occurs on only `29.93%` of consecutive pairs overall, shifting dramatically by year:
   - **2023 (`178` pairs):** `1.12%` (`2/178`) within `±5`; mean absolute discrepancy `195.84` children (median `192.5`), mean signed discrepancy `+195.65`, correlation `r = 0.4560`.
   - **2024 (`197` pairs):** `17.26%` (`34/197`) within `±5`; mean absolute discrepancy `30.90` (median `19.0`), correlation `r = 0.8009`.
   - **2025 (`183` pairs):** `71.58%` (`131/183`) within `±5`; mean absolute discrepancy `4.44` (median `3.0`), correlation `r = 0.9802`.

Furthermore, across `122` three-day Thursday-to-Sunday gaps, the mean absolute census change is `165.1` children (`~2.9x` the 1-day mean of `56.3`), while Sunday's reported net flow averages `-75.39` against a `-150.18` three-day census drop—indicating unreported Friday/Saturday movements are captured in Sunday's stock level even when Sunday's flow figure reflects single-day activity. **Consequently, care load cannot be derived deterministically by accumulating reported flows**, and unreported flow days are never imputed or forward-filled during modeling.

---

## 3. Exploratory Data Analysis

Time-series structure was analyzed in `notebooks/01_eda.ipynb` using time interpolation strictly for seasonal-trend decomposition (STL, period `7`, robust) and autocorrelation diagnostics (never in modeling):

| Year | Reported Days | HHS Care Min | HHS Care Mean | HHS Care Std | HHS Care Max | Mean Intake | Mean Transfers | Mean Discharges | Mean Net Flow |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 230 | 5,679 | 8,646.1 | 1,588.6 | 11,516 | 117.6 | 157.1 | 288.0 | -131.0 |
| 2024 | 251 | 5,664 | 7,043.0 | 1,071.9 | 10,870 | 148.1 | 209.4 | 205.9 | +3.4 |
| 2025 | 239 | 1,972 | 2,542.8 | 841.5 | 6,405 | 13.0 | 16.6 | 29.0 | -12.4 |

![STL Decomposition of HHS Care Load](figures/eda_stl_decomposition.png)

![HHS Care Load and Recorded Discharges by Year Regime](figures/eda_regime_comparison.png)

![Autocorrelation and 1-Day Flow vs Census Reconciliation](figures/eda_acf_and_flow_reconciliation.png)

Key empirical findings:
- **Strong trend and weekly cadence:** STL trend strength is `0.9992` and weekly seasonal strength is `0.2519`. On observed reports, mean discharges peak on Sunday (`206.14`) and Thursday (`205.69`) and dip mid-week (`136.11` Tuesday), reflecting operational release scheduling.
- **Non-stationarity in levels:** Augmented Dickey-Fuller (ADF) fails to reject a unit root on levels (`p = 0.6635`) but strongly rejects on first differences (`p = 0.000012`). First-difference autocorrelation shows substantial persistence and weekly seasonality: `ACF(1) = 0.5863`, `ACF(7) = 0.6226`, `ACF(14) = 0.4728`.
- **Structural regime shift:** Mean care load fell by `70.6%` between 2023 (`8,646.1`) and 2025 (`2,542.8`), while mean daily discharges dropped from `288.0` to `29.0`. The September–December 2025 holdout (`77` reports) resides in a narrow low-census band (`2,010` to `2,484`), ending at `2,484`.

---

## 4. Methodology

### 4.1 Calendar Alignment and Leakage Controls
- Raw stocks and flows remain `NaN` on unreported calendar days.
- Only stock helper copies (`hhs_load_ffill`, `cbp_load_ffill`) are causally forward-filled to supply defined calendar lags alongside `days_since_report` and `reports_last_7d`.
- **Targets:**
  - `care_load`: observed `hhs_load` at `t + h` (`h in {1, 7, 14, 28}` calendar days), scored strictly when `t + h` is reported.
  - `discharge_demand`: mean reported `discharges` over `(t, t + h]` (`h in {7, 14}`), scored when at least one report exists in `(t, t + h]`.
  - `net_pressure`: mean reported `transfers - discharges` over `(t, t + h]` (`h in {7, 14}`).
- For machine learning models, `care_load` targets are transformed to deltas `hhs_load[t + h] - hhs_load_ffill[t]` so tree ensembles do not attempt to extrapolate outside historical census bounds.

### 4.2 Feature Engineering
All `59` features at origin `t` depend strictly on observations dated `<= t` and deterministic calendar properties of `t` and `t + h`:
- **Lags (`0, 1, 7, 14` days):** causally forward-filled stocks, `1/7/14`-day HHS stock differences, and raw flow lags.
- **Rolling statistics (`7, 14` days):** trailing mean and variance computed exclusively over observed reports (`min_periods=1` for mean, `2` for variance).
- **Calendar & Gap:** origin and target day-of-week, month, observed U.S. federal holiday indicators, `days_since_report`, and `reports_last_7d`.

### 4.3 Candidate Models
All seven models implement a single `Forecaster.fit(frame, target, horizon) -> predict(origin)` contract:
1. **Naive Persistence (`naive`):** Latest reported value on or before origin `t`.
2. **Moving Averages (`ma_7`, `ma_14`):** Trailing 7-day and 14-day mean over reported observations.
3. **SARIMA (`sarima`):** Daily `SARIMAX` accepting missing (`NaN`) days natively via state-space Kalman filtering, with `(p, d, q) in {(1,1,0), (0,1,1), (1,1,1)}` and weekly seasonal `(P, D, Q, 7) in {(0,0,0,7), (1,0,0,7), (0,1,1,7)}` selected by AIC on training data every `56` days, enforcing stationarity and invertibility (`enforce_stationarity=True`, `enforce_invertibility=True`). During development, unconstrained `enforce_stationarity=False` caused unstable explosive roots on missing-data series (exceeding `1e77`), which stationarity constraints eliminated completely.
4. **Exponential Smoothing (`exp_smoothing`):** Additive damped-trend Holt model on `hhs_load_ffill` for census and on reported flow sequences for `discharge_demand` and `net_pressure`.
5. **Random Forest (`random_forest`):** Direct `120`-tree ensemble (`max_depth=8`, `min_samples_leaf=5`, `seed=42`) with median imputation inside each fold pipeline.
6. **Gradient Boosting (`gradient_boosting`):** Direct `150`-stage boosting (`learning_rate=0.05`, `max_depth=3`, `subsample=0.8`, `max_features=0.5`, `seed=42`).

### 4.4 Validation, Uncertainty, and Early Warning
- **Expanding walk-forward validation:** Weekly origins (`step = 7` days) from `2024-01-01` through `2025-08-31`, enforcing `target_end_date < 2025-09-01` for pre-holdout selection. Boundary origins in late August whose target windows cross `2025-09-01` are tagged `boundary_overlap` and excluded from pre-holdout metrics.
- **Weekday sensitivity check:** All pre-holdout comparisons were repeated on a `3`-day origin step (`sensitivity_3d`) so model rankings are not tied to a single weekday.
- **Untouched holdout (`>= 2025-09-01`):** Model selections per `(target, horizon)` were frozen solely on pre-holdout primary 7-day MAE prior to evaluating the holdout once.
- **Empirical prediction intervals & breach probability:** For each forecast origin `t`, 80% (`[q10, q90]`) and 95% (`[q025, q975]`) intervals are formed from empirical out-of-sample residuals of the same `(target, horizon, model)` whose `target_end_date <= t`. Breach probability at threshold `C` is the empirical share of `point + past_residuals > C`, raising Watch at `>= 0.10` and Alert ("Act: review capacity") at `>= 0.30`.

---

## 5. Results

### 5.1 Pre-Holdout Walk-Forward Comparison (`2024-01-01` to `2025-08-31`)

All models were evaluated on identical eligible dates (`n = 85, 83, 82, 80` for `care_load` horizons `1, 7, 14, 28`; `n = 86, 85` for `7` and `14`-day flow targets).

| Target | Horizon | Selected Model | Selected MAE | Naive MAE | Skill vs. Naive | 2nd Best Model (MAE) | Sensitivity 3d Winner (MAE) |
|---|---:|---|---:|---:|---:|---|---|
| `care_load` | 1d | `random_forest` | **40.17** | 55.75 | +27.95% | `sarima` (40.74) | `random_forest` (36.16) |
| `care_load` | 7d | `sarima` | **149.78** | 198.96 | +24.72% | `exp_smoothing` (162.63) | `sarima` (137.50) |
| `care_load` | 14d | `sarima` | **297.70** | 359.22 | +17.13% | `exp_smoothing` (321.50) | `sarima` (294.22) |
| `care_load` | 28d | `exp_smoothing` | **576.58** | 587.00 | +1.78% | `naive` (587.00) | `exp_smoothing` (544.48) |
| `discharge_demand` | 7d | `sarima` | **15.11** | 19.95 | +24.26% | `ma_7` (15.53) | `ma_7` (15.56) |
| `discharge_demand` | 14d | `ma_14` | **16.15** | 20.22 | +20.15% | `sarima` (16.22) | `exp_smoothing` (15.71) |
| `net_pressure` | 7d | `sarima` | **24.14** | 26.60 | +9.27% | `exp_smoothing` (24.92) | `exp_smoothing` (25.71) |
| `net_pressure` | 14d | `sarima` | **27.20** | 31.02 | +12.33% | `exp_smoothing` (28.04) | `exp_smoothing` (28.57) |

**Statistical vs. Machine Learning trade-off:** Random Forest (`40.17`) and Gradient Boosting (`41.64`) excel at 1-day `care_load` forecasting (`+25%` to `+28%` over naive), exploiting short-lag momentum and day-of-week effects. At 14–28 days, however, tree ensembles overfit earlier 2023–2024 downward shocks (`RF` 28d `MAE = 956.30`, `-62.91%` vs. naive), whereas state-space `SARIMA` and damped `Exponential Smoothing` adapt smoothly to local trends and remain stable across both the `7d` and `3d` step schedules.

![Care Load MAE Across Models in Walk-Forward and Holdout](figures/paper_model_mae_comparison.png)

### 5.2 Untouched Holdout Evaluation (`2025-09-01` to `2025-12-21`)

After freezing selections above, the holdout was evaluated once (`n = 16, 14, 13, 11` for `care_load`; `n = 15, 14` for flows):

| Target | Horizon | Frozen Model | Holdout MAE | Holdout RMSE | Holdout MAPE | Naive Holdout MAE | Skill vs. Naive | Robustness (`HO / WF`) | 80% Coverage |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `care_load` | 1d | `random_forest` | **4.05** | 5.11 | 0.18% | 4.81 | +15.82% | 0.1009 | 100.0% |
| `care_load` | 7d | `sarima` | **19.34** | 24.85 | 0.88% | 32.93 | **+41.27%** | 0.1291 | 100.0% |
| `care_load` | 14d | `sarima` | **31.95** | 49.44 | 1.44% | 66.38 | **+51.87%** | 0.1073 | 100.0% |
| `care_load` | 28d | `exp_smoothing` | **84.58** | 92.90 | 3.67% | 123.45 | +31.49% | 0.1467 | 100.0% |
| `discharge_demand` | 7d | `sarima` | **1.75** | 2.05 | 17.24% | 2.81 | +37.78% | 0.1159 | 100.0% |
| `discharge_demand` | 14d | `ma_14` | **1.59** | 1.91 | 15.58% | 2.85 | +44.20% | 0.0986 | 100.0% |
| `net_pressure` | 7d | `sarima` | **2.97** | 3.67 | — | 4.78 | +37.77% | 0.1232 | 100.0% |
| `net_pressure` | 14d | `sarima` | **2.88** | 3.38 | — | 3.67 | +21.38% | 0.1060 | 100.0% |

*Note:* MAPE is omitted for `net_pressure` because values cross zero. Holdout `care_load` beats the PRD `>= 10%` improvement criterion at both 7 days (`+41.27%`) and 14 days (`+51.87%`). Notably, `SARIMA` also achieved `66.41` MAE (`+46.21%`) at 28 days on the holdout compared to `exp_smoothing`'s `84.58`.

### 5.3 Interval Calibration, Stability, and Surge Lead Time

- **Empirical vs. nominal interval coverage:** Across pre-holdout walk-forward origins, empirical 80% coverage for selected models ranges from `81.01%` (`discharge_demand` 14d `ma_14`) and `86.42%` (`discharge_demand` 7d `sarima`) to `87.50%–96.15%` (`care_load` horizons). On the calm late-2025 holdout, expanding residual intervals cover `100.0%` of outcomes—wider than the PRD `75%–85%` calibration target because pooled 2024–early 2025 residuals include large structural adjustments (`robustness_ratio` `0.10–0.15`).
- **Stability Index:** Per-origin weekly error variance exceeds the mean across 2024–2025 (`stability_index = 0.0` for `care_load`), while monthly-aggregated `monthly_stability_index` reaches `0.4142` (`discharge_demand` 7d `sarima`) and `0.2516` (`net_pressure` 7d `sarima`).
- **Illustrative Surge Lead Time (`SARIMA`, alert probability `>= 0.30`):** Evaluating upward crossings across reference thresholds illustrates early-warning behavior, though small event counts (`n = 2` per threshold) make lead times indicative only:
  - Threshold `2,400`: `2/2` crossings detected (`2025-05-15` alerted `24` days early; `2025-11-30` alerted `27` days early; mean `25.5` days).
  - Threshold `6,200`: `2/2` detected (`2024-08-28` alerted `2` days early; `2024-12-04` alerted `23` days early; mean `12.5` days).
  - Threshold `7,500`: `2/2` detected (`2024-05-01` alerted `2` days early; `2024-05-30` alerted `24` days early; mean `13.0` days).

### 5.4 Operational Outlook as of December 21, 2025

From the final observed census of `2,484` children (`14`-day mean transfers `8.6`, discharges `9.5`), frozen models project gradual near-term growth in care load alongside slightly negative net flow (`-3.7`/day, labeled `falling`):

![HHS Care Load Outlook Fan from December 21, 2025](figures/paper_forecast_fan_dec2025.png)

- **Care load:** `+1d` (`2025-12-22`, RF): `2,484` (`80%`: `2,434–2,537`); `+7d` (`2025-12-28`, SARIMA): `2,501` (`80%`: `2,275–2,653`); `+14d` (`2026-01-04`, SARIMA): `2,519` (`80%`: `2,059–2,893`); `+28d` (`2026-01-18`, ETS): `2,521` (`80%`: `1,316–3,181`).
- **Discharge demand (recorded placements):** `13.2` per reporting day over `+7d` (`80%`: `0.0–31.0`) and `9.5` over `+14d` (`80%`: `0.0–20.8`).

---

## 6. Limitations and Ethical Guardrails

1. **Unexplained historical stock-flow divergence and missing capacity limit:** No official shelter capacity column exists, and 2023–2024 census changes deviate substantially from reported flows (`1.12%`–`17.26%` agreement within `±5`), preventing deterministic flow-balance modeling.
2. **Undocumented source metadata:** The meaning of the asterisk on `Children apprehended and placed in CBP custody*` and whether Sunday flows accumulate Friday–Saturday activity remain unverified open questions.
3. **Conservative uncertainty intervals after regime contraction:** Expanding residual quantiles react slowly when operational volatility drops sharply, yielding `100%` holdout coverage (`0.10–0.15` robustness ratio).
4. **Scenario overlays are linear what-if tools:** Scenario adjustments add delta net flows over expected Sunday–Thursday reporting days and are not fitted causal policy models.
5. **Aggregate scope only:** All forecasts apply strictly to aggregate capacity planning and must never be used to inform decisions regarding any individual child.

---

## 7. Recommendations

1. **Operationalize `SARIMA` + `Random Forest (1d)` + `Exponential Smoothing (28d)` via the offline pipeline** to supply weekly 1–28 day capacity briefs with explicit uncertainty bands.
2. **Confirm operational capacity thresholds and data-feed ownership** with HHS program leadership so warning panels monitor actual shelter bed limits rather than user-entered assumptions.
3. **Evaluate rolling-window residual calibration (e.g., trailing 26–52 weeks)** in future pipeline revisions once additional 2026 low-volatility history accrues, keeping out-of-sample walk-forward calibration strictly causal.
4. **Audit Friday/Saturday reporting conventions and the CBP intake asterisk** with data stewards before adding multi-step exogenous covariates.
