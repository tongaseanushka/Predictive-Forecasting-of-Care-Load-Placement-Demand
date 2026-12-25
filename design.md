# Dashboard Design

## 1. Principle
Answer "how many, how sure, and do we need to act?" first. Model detail comes after. One memorable element: the forecast fan, where recorded history runs into a widening range.

## 2. Pages
| Page | Content |
|---|---|
| Outlook (default) | status sentence, care load chart, warning panel, net pressure |
| Discharges | placement forecast for 7 and 14 days, recent history |
| Scenarios | sliders and baseline vs scenario chart |
| Model comparison | error by model and horizon, coverage, backtest chart |
| About the data | gaps, definitions, limitations |

## 3. Outlook wireframe
```
+-----------+------------------------------------------------------+
| Horizon   | UAC care outlook               Data as of <date>     |
| Model     | <Status sentence: expected level, range, risk>       |
| Threshold +------------------------------------------------------+
|           |  history ------------\___ . . . forecast             |
| Pages     |                          ::::: 80% and 95% ranges    |
|           |  - - - - - - - - capacity threshold - - - - - - -    |
|           +---------------------------+--------------------------+
|           | Chance of exceeding limit | Net pressure and trend   |
+-----------+---------------------------+--------------------------+
```
Status sentence template: "In {h} days, about {point} children are expected in HHS care (80% range {low} to {high})."

## 4. Visual tokens
| Token | Hex | Use |
|---|---|---|
| ink | `#1B2A3A` | text, recorded data |
| paper | `#FFFFFF` | background |
| mist | `#EEF2F5` | sidebar, panels |
| forecast | `#1F5FA8` | forecast line and ranges |
| watch | `#A66300` | elevated risk |
| alert | `#B3261E` | high risk |

Type: Public Sans, with a system sans-serif fallback. Sizes: 28 page title, 20 status sentence, 16 body, 13 captions. Left aligned, tabular numerals in tables.

## 5. Charts
- Recorded data solid ink; forecast dashed blue; 80% band darker than 95%.
- Unreported days appear as gaps in points, not as invented values.
- Mark where data ends with a vertical line.
- Census charts may use a non-zero axis, clearly labelled. Flow bar charts start at zero.
- Hover shows date, value and range.

## 6. Controls
| Control | Options | Default |
|---|---|---|
| Horizon | 1, 7, 14, 28 days | 14 |
| Model | Best (by backtest) or any model | Best |
| Capacity threshold | number input | empty |
| Scenario | transfers and discharges, -50% to +100% | 0% |

## 7. Risk states
| State | Probability | Label |
|---|---|---|
| Low | below 0.1 | "Low risk" |
| Watch | 0.1 to below 0.3 | "Watch" |
| High | 0.3 and above | "Act: review capacity" |

Always pair colour with a text label. The High cut-off follows the alert level in `config.yaml`.

## 8. Empty and error states
- No threshold: "Enter a capacity threshold to see breach risk."
- Missing artifacts: "No forecasts found. Run `python run_pipeline.py`."
- Scenario active: "What-if estimate. It assumes your change in flows carries straight into census."

## 9. Accessibility and layout
Contrast of at least 4.5:1 for text, keyboard-usable controls, a data table under each chart, panels stack on narrow screens.
