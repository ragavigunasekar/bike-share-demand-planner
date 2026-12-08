# Bike Share Demand Planner with Explainable Forecasts

A CPU-friendly, leakage-aware prototype for 24-hour-ahead bike rental forecasting using the UCI Bike Sharing hourly dataset.

## 1. Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python download_data.py
```

## 2. Run the experiment

```bash
python -m src.pipeline
```

This creates `artifacts/` containing:
- rolling predictions for all 24 hours on each of the final 28 calendar days
- model comparison metrics and runtime
- validation tuning results
- the selected model and metadata

Then launch the dashboard:

```bash
streamlit run app.py
```

## 3. Forecast-time information and leakage policy

The final 28 calendar days are held out as the test period. Model training and tuning happen strictly before that period; the final 14 pre-test days are used for tuning. Each test date is forecast as a full 24-hour block. Actual rentals from a test date are added to history only after all 24 predictions for that date have been generated; they may be used for the following date's forecast. Metrics use only timestamps with known actual counts. The supplied data has 165 missing hourly timestamps overall and 670 known actuals among the 672 final test hours.

The primary feature model uses calendar information known in advance and lagged rental counts observed before the forecast day. The source dataset contains realised weather observations, not archived weather forecasts. Those realised weather values are therefore excluded rather than pretending that tomorrow's weather was known. `casual` and `registered` are also excluded because they sum to the target `cnt`.

## 4. Models and tuning

The experiment compares:
1. Same-hour-last-week seasonal-naive baseline, with an earlier-history fallback if a prior-week timestamp is missing.
2. HistGradientBoostingRegressor with calendar and past-demand features.
3. SARIMAX with hourly and 24-hour seasonal autoregressive structure, retaining absent hourly timestamps as missing values.

Three HistGradientBoosting configurations vary iteration count, tree leaf capacity and regularisation. The best validation MAE configuration is refitted on all pre-test data and evaluated on the untouched final 28 days.

The originally requested SARIMAX `(1,0,1) × (1,0,1,24)` did not converge in the CPU run and emitted numerical warnings during its daily updates. It was replaced with the simpler seasonal autoregressive SARIMAX `(1,0,0) × (1,0,0,24)`: this converged, retains a classical hourly time-series model with a 24-hour seasonal component, and is extended with each completed day (`extend`, without refitting). Missing timestamps remain NaN. The pipeline records each model's test-forecast runtime, each tuning run's runtime, and total elapsed time in its output.

### Pre-test model-family selection

The reproducible `python -m src.validation_comparison` experiment uses two earlier chronological windows, both strictly before the existing final tuning window (Nov 20-Dec 3, 2012) and untouched test period (Dec 4-31, 2012):

- HGB configuration tuning: Oct 23-Nov 5, with training strictly before Oct 23.
- Cross-family selection: Nov 6-19, with all model history/training strictly before Nov 6.

For both windows, each forecast date is predicted as a complete 24-hour block; that date's recorded rentals are incorporated only before forecasting the next date. Evaluation ignores missing actuals, and weather is not used. The family comparison contains 335 known actuals from 336 hourly slots. SARIMAX retains missing hours as NaN and extends its fitted state after each completed day.

The earlier HGB tuning selected the deeper configuration (`max_iter=200`, `max_leaf_nodes=31`, `l2_regularization=1.0`) by MAE (54.420; RMSE 94.821 across 300 known hours). The separate family-selection results were:

| Model | Validation MAE | Validation RMSE | Runtime |
|---|---:|---:|---:|
| HistGradientBoosting (deeper configuration) | 48.993 | 72.907 | 1.172 s |
| Same hour last week | 59.734 | 95.470 | 0.120 s |
| SARIMAX `(1,0,0) × (1,0,0,24)` | 77.833 | 114.634 | 23.434 s |

HistGradientBoosting is selected by this validation comparison because it has the lowest MAE and RMSE; this conclusion is based on the Nov 6-19 validation window, not the final test results. The baseline is fastest and remains a useful simple comparator; SARIMAX is substantially slower in this run and has higher error. Exact per-run values are saved separately in `artifacts/model_selection_tuning.csv` and `artifacts/model_selection_validation.csv`. This experiment does not modify the final test predictions, final test metrics, or final split.

## 5. Explainability

For HistGradientBoosting, the dashboard performs a model counterfactual: it replaces the five historical-demand inputs with their same-weekday-and-hour medians from pre-test training history and recomputes the model output. The dashboard verifies that the cited inputs change predictions and reports how many hours changed. The difference is a quantified, model-faithful sensitivity check, not a causal effect. Baseline explanations describe its copy-forward/fallback rule; SARIMAX explanations describe its hourly and daily seasonal structure without claiming explicit calendar effects. The app flags holidays, limited history, and unmodelled weather or exceptional conditions.

## 6. Important limitations

- The data are city-wide totals, not station-level rentals; recommendations are operational prompts, not station-specific dispatch plans.
- The data cover only 2011–2012 and may not represent present-day travel patterns.
- No archived next-day weather forecast is included, so weather is intentionally omitted.
- Counterfactual feature replacement is a local sensitivity analysis; correlated features mean effects should not be interpreted as independent causal contributions.
- The dataset has some missing hourly timestamps. Evaluation is performed only where an actual count exists.

## 7. Dataset citation

Fanaee-T, H. (2013). *Bike Sharing*. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894

Dataset landing page: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

## 8. Demo checklist (3–5 minutes)

1. Pick a normal test day and explain the forecast chart and top three peaks.
2. Switch to the same-hour-last-week baseline; point out the changed predictions and metrics.
3. Pick a holiday/unusual day and explain the uncertainty warning.
4. Open the comparison and tuning tables; justify the selected model using measured MAE, RMSE, runtime and simplicity.
5. Switch among all three models and show the model-specific explanation; for HistGradientBoosting, show the counterfactual validation and explain that it is sensitivity, not causality.
6. State the leakage policy: only calendar information and demand history available before the forecast day; realised future weather excluded.

**Before recording:** run the experiment, inspect the generated metrics, test the app end-to-end, and make sure the README commands work in a fresh environment. Do not claim a model is best unless the measured test and validation results support that conclusion.
