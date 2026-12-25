# Rules

For anyone working on this project, human or AI assistant.

## Before you start
1. Read `memory.md`, then the current phase in `phases.md`.
2. Work on one phase at a time. Do not start the next until exit criteria pass.
3. If a request conflicts with `PRD.md`, ask before changing scope.

## Data
4. Never edit files in `data/raw/`.
5. No random shuffling or random splits, ever.
6. A feature may use only data dated on or before the forecast origin.
7. Never back-fill, centre a rolling window or interpolate in the modelling path.
8. Never train on or score against filled-in values as if observed.
9. Never assume census equals the previous census plus net flow.
10. Fit scalers and choose hyperparameters on training data only.

## Modelling
11. Every model is compared with naive persistence on the same dates.
12. Do not tune on the holdout. Record each time it is opened in `memory.md`.
13. Fix random seeds. Keep settings in `config.yaml`, not in code.
14. Every forecast carries an interval.
15. Report weak or negative results as they are.
16. Never invent a number for a report or screen. It must come from `artifacts/`.

## Code
17. Type hints and short docstrings on public functions.
18. Logic lives in `src/`; the app only loads and displays.
19. Add or update a test with each change in `src/`.
20. Ask before adding a dependency.
21. No silent `except`. Fail with a message that says what to fix.

## Required tests
- Parsing handles commas, blank rows and descending order.
- Changing data after the origin does not change features at the origin.
- No training target overlaps the test period.
- Interval bounds are ordered: lower 95 ≤ lower 80 ≤ upper 80 ≤ upper 95.
- Metrics match a hand-worked example.
- A zero-change scenario equals the baseline.

## Writing and ethics
22. These figures describe children. Use neutral, factual language; avoid words such as "flood" or "influx wave".
23. Discharges are recorded placements, not unmet demand. Say so where they appear.
24. State limitations in the paper, summary and dashboard.
25. Do not present forecasts as a basis for decisions about any individual child.

## Done means
Tests pass, the pipeline runs from a clean clone, and `memory.md` is updated.
