# Bike Share Demand Planner

A reproducible bike-rental forecasting project built around the UCI Bike Sharing hourly dataset. It compares a seasonal-naive benchmark, a HistGradientBoosting model, and a seasonal SARIMAX model, then presents 24-hour forecasts and model-specific explanations in a Streamlit dashboard.

The evaluation is chronological and leakage-aware: each forecast date is predicted as a complete 24-hour block, and that date's observed rentals are added to history only after all of its predictions have been made.

## Project highlights

- Reproducible data download, training, validation, and evaluation scripts.
- Rolling day-ahead forecasts with explicit treatment of missing hourly observations.
- Validation-based model and configuration selection, kept separate from the final test period.
- A Streamlit dashboard for comparing forecasts, known actuals, metrics, and model-specific explanations.
- Saved prediction, comparison, tuning, and metadata artifacts for inspecting the reported results.

## Quick start

Run commands from the repository root. Python 3.10 or later is recommended.

### Clone the repository

**Windows PowerShell**

```powershell
git clone https://github.com/ragavigunasekar/bike-share-demand-planner.git
Set-Location bike-share-demand-planner
```

**macOS / Linux**

```bash
git clone https://github.com/ragavigunasekar/bike-share-demand-planner.git
cd bike-share-demand-planner
```

### Create an environment and install dependencies

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The repository includes the hourly dataset and the saved artifacts used by the dashboard. If `data/hour.csv` is missing, download and extract the official UCI dataset with:

```text
python download_data.py
```

### Reproduce the final experiment

```text
python -m src.pipeline
```

This regenerates the final model comparison, HGB tuning results, rolling test predictions, fitted HGB model, and metadata under `artifacts/`.

The separate pre-test model-selection experiment can be reproduced with:

```text
python -m src.validation_comparison
```

It writes its earlier HGB configuration-tuning and model-family validation results to `artifacts/model_selection_tuning.csv` and `artifacts/model_selection_validation.csv`. Neither experiment requires or uses a test-based model-selection step.

### Launch the dashboard

```text
streamlit run app.py
```

The dashboard reads `data/hour.csv` and the saved files in `artifacts/`. It provides a date and model selector, a forecast-versus-actual chart, test metrics, peak-hour summaries, model-specific explanations, and a comparison/tuning view. Missing actual rentals are displayed as missing, not as zero.

## Project structure

```text
.
├── app.py
├── download_data.py
├── requirements.txt
├── EXPLANATION_METHOD.md
├── src/
│   ├── pipeline.py
│   └── validation_comparison.py
├── data/
│   └── hour.csv
└── artifacts/
    ├── best_model.joblib
    ├── metadata.json
    ├── model_comparison.csv
    ├── tuning_results.csv
    ├── model_selection_tuning.csv
    ├── model_selection_validation.csv
    └── *_test_predictions.csv
```

## Models and forecasting procedure

| Model | Approach |
|---|---|
| Same-hour-last-week baseline | Copies the value from the same hour seven days earlier. If that timestamp is missing, it falls back to the latest earlier observation at that hour, then to the mean of prior history. |
| HistGradientBoosting | Uses calendar features and past demand, including 24-, 168-, and 336-hour lags and rolling historical means. The saved final configuration is `max_iter=200`, `max_leaf_nodes=31`, `l2_regularization=1.0`, `learning_rate=0.08`, and `random_state=42`. |
| SARIMAX | Uses `order=(1, 0, 0)` and `seasonal_order=(1, 0, 0, 24)` to model hourly demand and 24-hour seasonal structure. The fitted filter is extended with each completed day without refitting. |

The final SARIMAX specification is the simpler seasonal autoregressive replacement for an earlier, more complex `(1, 0, 1) × (1, 0, 1, 24)` attempt, which did not converge in the recorded CPU run and produced numerical warnings during daily updates. The current pipeline checks convergence and stops rather than reporting SARIMAX metrics if the fitted model does not converge; the saved run records successful convergence.

## Validation, test design, and leakage prevention

### Earlier pre-test model selection

The standalone `src.validation_comparison` experiment uses two chronological windows that both precede the final tuning and test periods:

1. **HGB configuration tuning: Oct 23–Nov 5, 2012.** Candidate configurations are trained using data strictly before Oct 23. The deeper configuration was selected by MAE from 300 known hourly actuals.
2. **Model-family validation: Nov 6–19, 2012.** Each model is initialized or trained using data strictly before Nov 6; validation dates are forecast one at a time, with each date's actuals added only after its full 24-hour forecast. The HGB configuration was fixed using the earlier tuning window. This comparison has 335 known actuals across 336 hourly slots and selects the model family by validation MAE (RMSE breaks a tie).

| Model-family validation | MAE | RMSE | Runtime |
|---|---:|---:|---:|
| HistGradientBoosting (deeper configuration) | 48.99 | 72.91 | 1.172 s |
| Same hour last week | 59.73 | 95.47 | 0.120 s |
| SARIMAX `(1,0,0) × (1,0,0,24)` | 77.83 | 114.63 | 23.434 s |

The validation comparison selects HistGradientBoosting. The times are the recorded runtimes from that validation run; HGB timing includes fitting and validation forecasting, baseline timing covers its forecasts, and SARIMAX timing includes fitting and validation forecasting.

The earlier HGB configuration-tuning results are:

| Configuration | `max_iter` | `max_leaf_nodes` | `l2_regularization` | MAE | RMSE | Known actuals |
|---|---:|---:|---:|---:|---:|---:|
| Compact | 120 | 15 | 1.0 | 60.40 | 104.98 | 300 |
| Deeper | 200 | 31 | 1.0 | 54.42 | 94.82 | 300 |
| Regularized | 200 | 15 | 5.0 | 54.46 | 94.45 | 300 |

The deeper configuration was chosen by MAE, as defined by the experiment; the regularized configuration has a slightly lower RMSE in this tuning window.

### Final pipeline tuning and untouched test evaluation

The final experiment tunes HGB on **Nov 20–Dec 3, 2012**, using training data strictly before Nov 20. It selects the deeper configuration by MAE, refits it on all data before the test period, and then evaluates all three models on the untouched **Dec 4–31, 2012** test period.

| Final HGB tuning configuration | `max_iter` | `max_leaf_nodes` | `l2_regularization` | MAE | RMSE | Known actuals |
|---|---:|---:|---:|---:|---:|---:|
| Compact | 120 | 15 | 1.0 | 60.40 | 90.83 | 335 |
| Deeper | 200 | 31 | 1.0 | 57.19 | 89.38 | 335 |
| Regularized | 200 | 15 | 5.0 | 57.23 | 87.47 | 335 |

For each test date, the pipeline produces all 24 hourly predictions before adding that date's observed counts to demand history. Those counts can inform the following date's forecast, matching a rolling day-ahead evaluation. This applies to the HGB and seasonal-naive forecasts; SARIMAX forecasts a full day and extends its filter with that completed day's observations.

The test period contains **672 hourly forecast slots, with known actual counts for 670 hours**; two timestamps have no recorded actual. Missing timestamps remain missing rather than being treated as zero. MAE and RMSE are calculated only for hours with known actual counts.

### Final test results

These metrics evaluate the selected methods on the untouched test period; **they are not used to select the model**. Values below are rounded to two decimals from `artifacts/model_comparison.csv`.

| Model | Test MAE | Test RMSE | Known actuals |
|---|---:|---:|---:|
| Same hour last week | 62.88 | 110.18 | 670 |
| HistGradientBoosting (selected by validation) | 43.68 | 72.27 | 670 |
| SARIMAX `(1,0,0) × (1,0,0,24)` | 59.63 | 86.76 | 670 |

Runtime values are machine- and environment-dependent. In the final comparison artifact, HGB runtime includes fitting the final estimator and producing rolling test forecasts; baseline runtime covers rolling forecasts; and SARIMAX runtime includes model fitting and test forecasting with daily filter extensions. HGB tuning runtimes cover fitting and evaluating each candidate configuration. The overall pipeline runtime is printed by the script and includes the broader experiment workflow.

## Explainability and observed weather

Explanations follow each model's actual forecasting method:

- **HistGradientBoosting:** The dashboard replaces five historical-demand inputs with their same-weekday-and-hour medians from pre-test history, then recomputes forecasts. It reports the resulting daily/hourly sensitivity and how many hourly forecasts changed. This is a model counterfactual, **not causal attribution**; correlated inputs are changed together.
- **Same-hour-last-week baseline:** Explanations identify the copied prior-week observation or the applicable fallback.
- **SARIMAX:** Explanations describe the hourly and daily seasonal demand structure, without attributing forecasts to explicit calendar or weather effects.

The forecasting models exclude realised weather because the dataset does not provide archived weather forecasts that would have been available day-ahead. The dashboard may use observed weather for a **retrospective unusual-day alert** when inspecting a historical test date. Those observations can help contextualize forecast error, but they are not forecasting inputs and do not mean future weather was used to generate predictions. The alert is qualitative; the app does not claim calibrated prediction intervals or statistical confidence.

See [EXPLANATION_METHOD.md](EXPLANATION_METHOD.md) for additional detail on the explanation design and its limits.

## Demo walkthrough

1. Launch the dashboard and select a date from the held-out test period.
2. Compare the forecast curve with actuals where observations are available.
3. Review the test MAE/RMSE, forecast total, and three predicted peak hours.
4. Switch between all three models and inspect each model's explanation.
5. Open **Model comparison and tuning** to review the saved comparisons and configuration results.
6. Treat unusual-day notices as retrospective context, and use local station-level information before making operational decisions.

## Project Screenshots

The screenshots below show the dashboard and its model-specific forecast views.

### Dashboard and forecast

![Dashboard overview showing the HistGradientBoosting forecast view](docs/screenshots/01-dashboard-overview.png)

*Dashboard overview with the selected test date, forecast chart, and app context.*

![Hourly HistGradientBoosting forecast compared with actual rentals](docs/screenshots/02-forecast-vs-actual.png)

*Hourly predicted and observed rentals, with test metrics and predicted peak-hour summary.*

### Explanations and model comparisons

![Peak-hour explanations and dashboard results](docs/screenshots/03-peak-hour-explanations.png)

*Peak-hour table and model explanation for the selected HistGradientBoosting forecast.*

![HistGradientBoosting counterfactual sensitivity explanation](docs/screenshots/04-explainability-counterfactual.png)

*Day-level and peak-hour counterfactual sensitivity; the dashboard explicitly notes this is not causal attribution.*

![Same-hour-last-week baseline forecast](docs/screenshots/05-baseline-comparison.png)

*Baseline forecast compared with actual rentals, with the baseline's test metrics and peak hours.*

![Retrospective holiday and observed-weather notices](docs/screenshots/06-holiday-weather-analysis.png)

*Historical holiday and observed-weather notices. These conditions are retrospective context, not day-ahead forecast inputs.*

![SARIMAX forecast results for a selected test date](docs/screenshots/07-sarimax-results.png)

*SARIMAX forecast and actual rentals, with test metrics and retrospective conditions for the selected date.*

![Model comparison and HGB tuning results in the dashboard](docs/screenshots/08-model-comparison-tuning.png)

*Dashboard comparison table and HGB tuning results.*

### Additional dashboard views

![Peak-hour explanations and validation comparison table](docs/screenshots/09-peak-explanations-and-validation.png)

*Peak-hour explanation alongside the model comparison and tuning panels.*

![Dashboard test-date and forecast-model selector](docs/screenshots/10-forecast-model-selector.png)

*Sidebar controls for choosing a test date and forecast model.*

## Demo Video

The final edited demo video was not attached with the screenshots, so it has not been copied into this repository or assessed for size. **Video link:** pending receipt of the final video and your review. If the file is too large for the repository, see [docs/demo/README.md](docs/demo/README.md) for hosting instructions. No video URL is available yet.

## Limitations

- The dataset contains city-wide totals, not station-level rentals; operational recommendations are prompts, not station-specific dispatch plans.
- The data cover 2011–2012 and may not represent present-day travel patterns.
- No archived next-day weather forecast is available, so weather is intentionally omitted from the forecasting models.
- Counterfactual feature replacement is a local sensitivity analysis. Correlated inputs mean its differences should not be interpreted as independent causal contributions.
- Some hourly timestamps are missing. Evaluation uses only timestamps with known actual counts.
- The app does not provide calibrated prediction intervals or statistical confidence scores.

## Dataset citation

Fanaee-T, H. (2013). *Bike Sharing*. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894

Dataset page: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
