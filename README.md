# UAC Care Load & Placement Demand Forecasting

An offline machine-learning and statistical time-series forecasting pipeline with a read-only Streamlit decision dashboard for HHS Unaccompanied Alien Children (UAC) aggregate care load (`1, 7, 14, 28` days), recorded discharge placements (`7, 14` days), and net operational pressure (`7, 14` days).

> **Scope & Ethics:** All forecasts apply strictly to aggregate program capacity planning. Never use model outputs as a basis for decisions about any individual child. Discharges measure recorded placements, not unmet demand.

---

## Quick Start

### 1. Environment setup
Requires **Python 3.11+** (verified on Python `3.12.5`).

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run tests
```bash
python -m pytest -v
```

### 3. Generate all forecasts, backtests, and KPIs (`artifacts/`)
```bash
python run_pipeline.py
```
*(Optional quick debug flag skipping the 3-day sensitivity schedule: `python run_pipeline.py --skip-sensitivity`.)*

### 4. Launch the Streamlit dashboard
```bash
streamlit run app/streamlit_app.py
```

---

## Repository Structure

```text
uac-forecast/
├── config.yaml                  # Seeds, horizons, validation dates, model hyperparameters
├── requirements.txt             # Exact pinned package versions
├── run_pipeline.py              # One-command offline training, backtest, intervals, and KPIs
├── data/
│   ├── raw/                     # Read-only source CSV (HHS_Unaccompanied_Alien_Children_Program.csv)
│   └── processed/               # Intermediate data quality report, EDA summary, pre-holdout checks
├── src/
│   ├── config.py                # YAML loader & path helpers
│   ├── ingest.py                # Schema validation, integer/date parsing, calendar alignment
│   ├── features.py              # Strictly causal lag, rolling, gap, and calendar features
│   ├── splits.py                # Expanding walk-forward origins & overlap-free training masks
│   ├── evaluate.py              # Metrics (MAE, RMSE, MAPE, Skill vs. Naive) & parallel runner
│   ├── intervals.py             # Causal empirical residual intervals & coverage checks
│   ├── kpis.py                  # Breach probability, risk classification, stability, surge lead time
│   ├── scenarios.py             # What-if flow overlay (`baseline + delta net flows`)
│   └── models/
│       ├── base.py              # Unified Forecaster interface
│       ├── baseline.py          # Naive persistence & 7/14-day Moving Averages
│       ├── statistical.py       # SARIMA (missing-data SARIMAX) & damped Exponential Smoothing
│       ├── ml.py                # Direct Random Forest & Gradient Boosting (delta care load)
│       └── registry.py          # Picklable model factories & display labels
├── app/
│   ├── streamlit_app.py         # Main read-only Streamlit dashboard
│   ├── components/              # Theme tokens, artifact loader, Plotly fan & backtest charts
│   └── views/                   # Outlook, Discharges, Scenarios, Model comparison, About the data
├── artifacts/                   # Generated outputs read by the app (clean.csv, forecasts.csv, backtest.csv, metrics.csv, kpis.json, manifest.json)
├── notebooks/
│   └── 01_eda.ipynb             # Executed EDA notebook (STL, regimes, ACF, flow reconciliation)
├── reports/
│   ├── research_paper.md        # Full technical & analytical paper
│   ├── executive_summary.md     # 2-page leadership brief
│   └── figures/                 # Generated EDA and report figures
└── tests/                       # Pytest suite (ingestion, leakage, splits, models, intervals, scenarios, UI)
```

---

## Key Modeling & Validation Safeguards

- **No future leakage or backfill:** Unreported calendar days (`355` of `1,075` days, mostly Fridays/Saturdays) remain `NaN` for flows and targets. Only `hhs_load_ffill` and `cbp_load_ffill` are causally forward-filled for lag features.
- **Zero holdout tuning:** Model selections per `(target, horizon)` were frozen on expanding pre-holdout walk-forward MAE (`2024-01-01` to `2025-08-31`) and verified against a `3`-day step sensitivity pass before evaluating the untouched holdout (`2025-09-01` to `2025-12-21`).
- **Artifacts-driven UI:** The Streamlit app never fits models at runtime; every view loads directly from `artifacts/` in under 3 seconds.

---

## Deployment

1. **Local / Internal Server:** Run `python run_pipeline.py` on data updates, verify `python -m pytest`, then serve `streamlit run app/streamlit_app.py --server.port 8501`.
2. **Streamlit Community Cloud:** Point the deployment entry file to `app/streamlit_app.py` with Python `3.11+` and `requirements.txt`. Commit precomputed `artifacts/` (or generate them in CI) subject to data-owner approval before publishing externally.

---

## Deliverables

- **Research Paper:** [reports/research_paper.md](reports/research_paper.md)
- **Executive Summary:** [reports/executive_summary.md](reports/executive_summary.md)
- **Dashboard:** `streamlit run app/streamlit_app.py`
