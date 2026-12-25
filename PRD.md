# PRD: UAC Care Load & Placement Demand Forecasting

Status: Draft v1.0. Items marked **(proposed)** are choices not given in the project brief.
Related: `architecture.md`, `rules.md`, `phases.md`, `design.md`, `memory.md`

## 1. Problem
HHS has daily program data but no short-term forecast of children in care, no estimate of discharge demand and no early warning of capacity stress. Responses come late, which raises the risk of overcrowding, staff burnout and longer stays.

## 2. Users
| User | Question they ask | Needs |
|---|---|---|
| HHS program leadership | Will we exceed capacity? | Plain risk statement, executive summary |
| Healthcare and shelter planners | When do we scale up or down? | 1 to 4 week forecast with ranges, warnings |
| Case management leads | How many placements are coming? | Discharge forecast |
| Analysts | Which model can I trust? | Backtests, model comparison, export |

## 3. Objectives
Primary:
1. Forecast children in HHS care.
2. Estimate the future imbalance between intake and exits (transfers in minus discharges).
3. Predict short-term discharge demand.

Secondary: early warnings, forecast uncertainty, and a statistical vs machine-learning comparison.

## 4. Data
Source: `HHS_Unaccompanied_Alien_Children_Program.csv`, 12 Jan 2023 to 21 Dec 2025.

| Source column | Internal name | Type |
|---|---|---|
| Date | `date` | date |
| Children apprehended and placed in CBP custody* | `cbp_intake` | daily flow |
| Children in CBP custody | `cbp_load` | stock |
| Children transferred out of CBP custody | `transfers` | daily flow |
| Children in HHS Care | `hhs_load` | stock (main target) |
| Children discharged from HHS Care | `discharges` | daily flow |

### Findings that shape the product
- The file has 1,170 rows: 720 hold data and 450 are blank.
- Rows run newest first. `hhs_load` is text with thousands separators.
- 355 of 1,075 calendar days have no record. Reports fall almost entirely Sunday to Thursday (2 Fridays, no Saturdays).
- `hhs_load` ranged from 1,972 to 11,516 and ended at 2,484. Recent behaviour differs sharply from 2023.
- Daily change in `hhs_load` often does not equal `transfers - discharges`. The share of consecutive-day pairs that agree within 5 children was 1% in 2023, 17% in 2024 and 72% in 2025. Census cannot be derived from the flows alone.
- There is no capacity column.
- The meaning of the asterisk on the intake column is not given.

## 5. Functional requirements
| ID | Requirement | Acceptance criterion |
|---|---|---|
| F1 | Load and validate the CSV | Reports row counts, gaps and rule violations; fails loudly on a schema change |
| F2 | Care load forecast | Point forecast plus 80% and 95% intervals at 1, 7, 14 and 28 calendar days **(proposed)** |
| F3 | Discharge demand forecast | Average discharges per reporting day over the next 7 and 14 days, with intervals |
| F4 | Net pressure forecast | Forecast `transfers - discharges`, labelled rising, steady or falling |
| F5 | Model selection and comparison | All models scored on identical origins and target dates |
| F6 | Confidence intervals | Empirical coverage shown next to each nominal level |
| F7 | Horizon selector | 1, 7, 14 or 28 days |
| F8 | Model toggle | Switch models without retraining in the app |
| F9 | Scenario comparison | Adjust transfers and discharges by a percentage and compare with the baseline |
| F10 | Early warning | User sets a capacity threshold; app shows breach probability and first warning date |
| F11 | Export | Forecast table as CSV |

Models required: naive persistence, moving average, ARIMA/SARIMA, exponential smoothing, Random Forest, Gradient Boosting.

## 6. KPI definitions (proposed)
| KPI | Definition |
|---|---|
| Forecast Accuracy (%) | `100 - MAPE`, per target and horizon |
| Surge Lead Time | Days between the first alert and the actual threshold crossing in backtests |
| Capacity Breach Probability | Probability that `hhs_load` on the horizon date exceeds the user's threshold |
| Forecast Stability Index | `max(0, 1 - std(fold MAE) / mean(fold MAE))` |
| Model Robustness | Holdout MAE divided by walk-forward MAE; near 1.0 is stable |

Also report MAE, RMSE, MAPE and error by horizon.

## 7. Success criteria (proposed)
- The selected model beats naive persistence MAE by at least 10% at 7 and 14 days on the untouched holdout.
- 80% intervals cover 75% to 85% of holdout actuals.
- The app renders any view in under 3 seconds from precomputed artifacts.
- A clean clone reproduces all results with one command.

If no model beats naive persistence, that is a valid finding. Report it and ship naive with intervals.

## 8. Non-functional requirements
Reproducible, explainable to non-technical readers, aggregate data only, readable on a laptop screen, accessible colour contrast.

## 9. Deliverables
1. Research paper: EDA, method, results, limitations, recommendations.
2. Streamlit dashboard.
3. Executive summary for government stakeholders (2 pages **(proposed)**).

## 10. Out of scope
Individual-level prediction, live data feeds, staffing optimisation, forecasting policy changes, deep learning models.

## 11. Risks
| Risk | Response |
|---|---|
| Policy-driven regime shifts | Show regime warnings; report error by period |
| Trees cannot extrapolate | Predict the change from the last value, not the level |
| Irregular reporting | Never score filled-in days |
| Data ends December 2025 | Show the "data as of" date on every view |
| Users treat forecasts as certain | Always show intervals |

## 12. Open questions
1. What capacity threshold (or thresholds) should be the default?
2. Do Sunday figures include Friday and Saturday activity?
3. What does the intake column's asterisk mean?
4. Why do census changes differ from the net flows, mainly in 2023 and 2024?
5. Is newer data available, and who will supply updates?
