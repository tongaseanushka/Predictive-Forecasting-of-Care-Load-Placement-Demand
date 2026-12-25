# Architecture

## 1. Approach
An offline pipeline trains and backtests models and writes artifacts. The Streamlit app only reads them. This keeps the app fast and the results reproducible.

```mermaid
flowchart LR
  A[Raw CSV] --> B[Ingest and validate]
  B --> C[Calendar alignment]
  C --> D[Features]
  D --> E[Models]
  E --> F[Walk-forward backtest]
  F --> G[Intervals and KPIs]
  G --> H[(artifacts/)]
  H --> I[Streamlit app]
  C --> J[EDA and research paper]
```

## 2. Stack
Python 3.11+, pandas, numpy, statsmodels, scikit-learn, Plotly, Streamlit, PyYAML, joblib, pytest. Pin exact versions in `requirements.txt`.

## 3. Repository layout
```
uac-forecast/
  PRD.md  architecture.md  rules.md  phases.md  design.md  memory.md
  config.yaml
  requirements.txt
  run_pipeline.py
  data/raw/            # source CSV, read only
  data/processed/
  src/
    ingest.py  features.py  splits.py  evaluate.py
    intervals.py  kpis.py  scenarios.py
    models/  base.py  baseline.py  statistical.py  ml.py
  app/
    streamlit_app.py
    views/  overview.py  care_load.py  discharge.py  compare.py  scenarios.py
    components/
  artifacts/           # generated
  notebooks/01_eda.ipynb
  reports/             # paper and executive summary
  tests/
```

## 4. Data layer
**Ingest:** drop fully blank rows, parse dates, strip commas from numbers, sort ascending, rename columns. Check: unique dates, non-negative integers, discharges not above HHS load. Flag, do not alter, rows where transfers exceed CBP load.

**Calendar alignment:** reindex to every calendar day and add `is_reported`.
- Raw values stay `NaN` on unreported days.
- A separate causally forward-filled copy of stocks (`cbp_load`, `hhs_load`) supports lag features, with `days_since_report`.
- Flows are never filled.
- Time interpolation is allowed only for EDA and decomposition (STL, period 7).

## 5. Features (all known at the forecast origin)
| Group | Features |
|---|---|
| Lags | values at t, t-1, t-7, t-14 calendar days |
| Rolling | 7 and 14 day mean and variance over reported values |
| Flow | `transfers - discharges`, plus 7 and 14 day means |
| Calendar | target day of week and month, US federal holiday flag |
| Gap | `days_since_report`, reports in the last 7 days |

## 6. Targets
| Target | Definition |
|---|---|
| Care load | `hhs_load` at t+h; ML models learn `hhs_load[t+h] - hhs_load[t]` |
| Discharge demand | mean reported `discharges` in (t, t+7] and (t, t+14] |
| Net pressure | mean reported `transfers - discharges` over the same windows |

h is 1, 7, 14 or 28 calendar days. Score only where the target date was reported.

## 7. Models
All implement one interface:

```python
class Forecaster:
    def fit(self, frame, target, horizon): ...
    def predict(self, origin) -> float: ...
```

| Family | Model | Notes |
|---|---|---|
| Baseline | Naive | last reported value |
| Baseline | Moving average | 7 and 14 day windows |
| Statistical | SARIMA | weekly period 7; statsmodels SARIMAX accepts missing values; small order grid chosen on training data by AIC |
| Statistical | Exponential smoothing | damped trend; uses the forward-filled series |
| ML | Random Forest | direct model per target and horizon |
| ML | Gradient Boosting | direct model per target and horizon |

## 8. Validation
- Expanding-window walk-forward, one origin every 7 days, starting January 2024.
- Final holdout: 1 September 2025 onward, used once after model choice is frozen.
- A training row is eligible only if its target window ends on or before the origin.
- Metrics by model, target, horizon and period. The holdout is a calm, low-census period, so always show walk-forward results beside it.

Origins stepped every 7 days all fall on one weekday, so also run a sensitivity pass with a 3 day step.

## 9. Intervals, warnings and scenarios
- **Intervals:** quantiles of past out-of-sample residuals per model, target and horizon, using only residuals known at that origin.
- **Breach probability:** share of `forecast + past residuals` above the threshold, at the horizon date.
- **Alert:** raised when that probability passes a configurable level (default 0.3).
- **Surge lead time:** backtest threshold crossings and record how early the alert fired. Report the event count; with few events the figure is only indicative.
- **Scenarios:** `baseline forecast + cumulative change in (transfers - discharges)` over expected reporting days. This is a what-if overlay, not a fitted causal model.

## 10. Artifacts
| File | Content |
|---|---|
| `clean.csv` | aligned data |
| `forecasts.csv` | origin, target, model, horizon, point, lower and upper bounds |
| `backtest.csv` | predictions and actuals per fold |
| `metrics.csv`, `kpis.json` | summaries |
| `manifest.json` | data hash, data end date, code version, run time |

## 11. Deployment
Run `python run_pipeline.py`, then `streamlit run app/streamlit_app.py`. Host on Streamlit Community Cloud or an internal server, subject to the data owner's approval.
