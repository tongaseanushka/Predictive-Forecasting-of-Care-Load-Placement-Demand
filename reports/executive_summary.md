# Executive Summary: UAC Care Load & Placement Demand Forecasting

**Prepared for:** HHS Program Leadership, Healthcare & Shelter Planners, Case Management Leads  
**Data As Of:** December 21, 2025 (`720` daily program reports from January 12, 2023 – December 21, 2025)  
**Scope:** Aggregate capacity and placement planning only; never for decisions regarding any individual child.

---

## Headline Outlook & Risk Statement

As of **December 21, 2025**, **2,484 children** are in HHS care. Based on validated forecasting models:
- **14-day care load outlook (Jan 4, 2026):** **~2,519 children** expected in HHS care (**80% range: 2,059 to 2,893**; 95% range: 1,640 to 3,127).
- **7-day care load outlook (Dec 28, 2025):** **~2,501 children** expected (**80% range: 2,275 to 2,653**).
- **28-day care load outlook (Jan 18, 2026):** **~2,521 children** expected (**80% range: 1,316 to 3,181**).
- **Placement demand & net pressure:** Recorded discharges are projected at **13.2 children per reporting day** over the next 7 days (`80%` range: `0–31`) and **9.5 per reporting day** over 14 days (`80%` range: `0–21`). Net pressure (`transfers - discharges`) is projected at **-3.7 children per reporting day** (`falling`), closely matching the recent 14-day averages of `8.6` transfers and `9.5` discharges per reporting day. *(Note: Discharges measure recorded placements out of care, not unmet placement demand.)*
- **Capacity breach status:** No bed-capacity limit is included in the public dataset. In the Streamlit dashboard, planners enter a facility or program threshold to compute the exact probability of exceedance (`Watch` at `>= 10%`, `Act: review capacity` at `>= 30%`).

---

## Key Analytical Findings & Validation Performance

### 1. Major Regime Shift Requires Adaptive Statistical Models
Program census shifted sharply across three years—averaging **8,646 children** in 2023 (`max 11,516`), **7,043** in 2024, and **2,543** in 2025 (`min 1,972`). Because tree-based ML models (`Random Forest`, `Gradient Boosting`) learn patterns from larger 2023–2024 drops, they perform best at 1-day horizons (`MAE = 40.2` vs. `55.8` naive) but drift over 14–28 days. State-space `SARIMA` (which natively handles missing Friday/Saturday reports) and damped `Exponential Smoothing` adapt better across regimes and lead at 7–28 days.

### 2. Accuracy Consistently Beats Naive Persistence
Evaluated on untouched holdout data (September 1 – December 21, 2025) after locking all model choices on earlier walk-forward validation (2024–August 2025):

| Planning Question | Horizon | Selected Model | Walk-Forward MAE (2024–Aug 2025) | Holdout MAE (Sep–Dec 2025) | Error Reduction vs. Naive (Holdout) |
|---|---:|---|---:|---:|---:|
| Children in HHS care | 1 day | Random Forest | 40.2 | **4.1** (0.18% MAPE) | +15.8% |
| Children in HHS care | 7 days | SARIMA | 149.8 | **19.3** (0.88% MAPE) | **+41.3%** |
| Children in HHS care | 14 days | SARIMA | 297.7 | **32.0** (1.44% MAPE) | **+51.9%** |
| Children in HHS care | 28 days | Exp. Smoothing | 576.6 | **84.6** (3.67% MAPE) | +31.5% |
| Recorded discharges / day | 7 days | SARIMA | 15.1 | **1.8** | +37.8% |
| Recorded discharges / day | 14 days | Moving Avg (14d) | 16.1 | **1.6** | +44.2% |
| Net pressure / day | 7–14 days | SARIMA | 24.1–27.2 | **2.9–3.0** | +21.4% to +37.8% |

### 3. Early Warning & Uncertainty Coverage
- **Conservative prediction intervals:** Because intervals reflect historical out-of-sample errors from higher-volatility 2024 periods alongside calmer 2025 months, empirical 80% intervals covered **81%–96%** of outcomes during 2024–Aug 2025 and **100%** during the calm Sep–Dec 2025 holdout (wider than the 75%–85% nominal band).
- **Indicative surge lead times:** Testing historical threshold crossings with `SARIMA` at a `30%` alert probability showed `2/2` crossings detected ahead of time at thresholds `2,400` (`25.5` days mean lead), `6,200` (`12.5` days), and `7,500` (`13.0` days). With only two events per level, lead times are indicative rather than statistical guarantees.

---

## Limitations & Recommended Next Actions

- **Data gaps and reconciliation:** Reports cover Sunday–Thursday (`355` of `1,075` days missing). Census changes do not equal `transfers - discharges` (agreeing within `±5` children on `1%` of consecutive pairs in 2023 vs. `72%` in 2025), so census forecasts never rely on accumulating reported flows.
- **Immediate actions for leadership:**
  1. **Define operational capacity thresholds** (program-wide and tiered watch levels) to activate automated `Watch` and `Act` alerts in the dashboard.
  2. **Confirm ongoing data-feed ownership** for post-December 2025 updates; re-running `python run_pipeline.py` refreshes all forecasts and dashboard views automatically.
  3. **Clarify reporting conventions** (specifically whether Sunday totals include weekend activity and what the CBP intake asterisk denotes) prior to expanding feature sets.
