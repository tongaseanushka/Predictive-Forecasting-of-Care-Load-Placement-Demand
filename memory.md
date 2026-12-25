# Project Memory

Read this first. Update it at the end of every working session. Keep it short.

## Current state
- Phase: 7 complete (all phases 0–7 finished and verified).
- Code: `src/`, `app/`, `tests/`, `notebooks/01_eda.ipynb`, `run_pipeline.py`, `reports/`, `README.md`.
- Next step: ready for operational review or live Streamlit serving (`streamlit run app/streamlit_app.py`).

## Data facts
- `HHS_Unaccompanied_Alien_Children_Program.csv`: 1,170 rows, 720 with data, 450 blank.
- 12 Jan 2023 to 21 Dec 2025, newest first; `hhs_load` is comma-formatted text.
- Reports are Sunday to Thursday almost always; 355 calendar days absent (2 Fridays: 2024-09-13, 2025-04-11; 0 Saturdays).
- `hhs_load`: min 1,972, max 11,516, last 2,484.
- Flows often do not reconcile with census, especially 2023 and 2024 (agree within 5 on consecutive days: 1.12% in 2023, 17.26% in 2024, 71.58% in 2025).
- 86 rows have transfers above CBP load. No duplicate dates, 0 negatives, 0 discharges > HHS load.

## EDA findings (Phase 2)
- STL (period 7, robust): trend strength `0.9992`, seasonal strength `0.2519`.
- `hhs_load` non-stationary (`ADF p=0.6635`), diff(1) stationary (`p=0.000012`); diff(1) ACF lag 1 `0.5863`, lag 7 `0.6226`.
- Regime shift: mean `hhs_load` 8,646 (2023) -> 7,043 (2024) -> 2,543 (2025).

## Phase 4 Pre-Holdout Comparison & Frozen Selections (`< 2025-09-01`)
- `care_load`: `random_forest` (1d: `40.17`, +27.95%), `sarima` (7d: `149.78`, +24.72%; 14d: `297.70`, +17.13%), `exp_smoothing` (28d: `576.58`, +1.78%).
- `discharge_demand`: `sarima` (7d: `15.11`, +24.26%), `ma_14` (14d: `16.15`, +20.15%).
- `net_pressure`: `sarima` (7d: `24.14`, +9.27%; 14d: `27.20`, +12.33%).

## Phase 5 Holdout & PRD §7 Check
- `care_load` 7d (`sarima`): Holdout MAE `19.34` (+41.27% vs Naive `32.93`) -> PASS (`>= 10%` target).
- `care_load` 14d (`sarima`): Holdout MAE `31.95` (+51.87% vs Naive `66.38`) -> PASS (`>= 10%` target).
- Holdout 80% interval coverage: `100.0%` across selected models (vs `75%–85%` target; walk-forward pre-holdout 80% coverage is `81.01%–96.15%`). Conservative over-coverage documented transparently.

## Decisions
| Decision | Reason |
|---|---|
| Horizons 1, 7, 14, 28 calendar days | match planning cycles (proposed) |
| ML predicts change from last value | census range shifted widely |
| Flows are never filled | unreported activity is unknown |
| Residual-based intervals | same method for every model |
| App reads precomputed artifacts | speed and reproducibility |
| `default_capacity_threshold: null` | PRD §12 user chose to continue with defaults |
| Frozen model selections in `config.yaml` | Selected on pre-holdout primary 7d MAE before opening holdout |
| Boundary overlap rows tagged separately | Prevent late-Aug origins whose targets reach Sept from mixing into pre-holdout stats |

## Open questions
PRD §12 items 1–5 documented as open assumptions/limitations.

## Holdout log
| Date | Why opened | Result |
|---|---|---|
| 24 Dec 2026 | First Phase 5 evaluation after freezing model selections | `care_load` 7d MAE `19.34` (+41.27% vs Naive), 14d MAE `31.95` (+51.87%); 80% coverage `100%` |
| 25 Dec 2026 | Clean-clone verification after separating `boundary_overlap` period label (zero model/parameter changes) | Bit-exact match across all CSV artifacts; 24/24 tests pass |

## Session log
| Date | Done | Next |
|---|---|---|
| 24 Dec 2026 | Profiled data; wrote PRD, architecture, rules, phases, design, memory | Phase 0 |
| 24 Dec 2026 | Phase 0–4 complete (`ingest.py`, `01_eda.ipynb`, `features.py`, `splits.py`, `evaluate.py`, `models/`) | Phase 5 |
| 25 Dec 2026 | Phase 5–7 complete (`run_pipeline.py`, Streamlit dashboard, `research_paper.md`, `executive_summary.md`, `README.md`, clean-clone verified, 24/24 tests pass) | Deliver & optionally launch dashboard |
