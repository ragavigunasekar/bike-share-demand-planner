from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.pipeline import (
    DEMAND_FEATURES,
    FEATURES,
    DemandHistory,
    load_data,
    make_feature_row,
)

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
st.set_page_config(page_title="Bike Share Demand Planner", page_icon="🚲", layout="wide")
st.title("🚲 Bike Share Demand Planner")
st.caption("24-hour demand forecasts with model-grounded explanations for operations teams.")


@st.cache_data
def data() -> pd.DataFrame:
    return load_data()


@st.cache_resource
def model():
    return joblib.load(ARTIFACTS / "best_model.joblib")


required_artifacts = [
    "metadata.json",
    "model_comparison.csv",
    "tuning_results.csv",
    "baseline_test_predictions.csv",
    "hgb_test_predictions.csv",
    "sarimax_test_predictions.csv",
    "best_model.joblib",
]
missing_artifacts = [name for name in required_artifacts if not (ARTIFACTS / name).exists()]
if missing_artifacts:
    st.error(
        "Model artifacts are missing. Run `python -m src.pipeline` first. Missing: "
        + ", ".join(missing_artifacts)
    )
    st.stop()

df = data()
metadata = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
dates = [pd.Timestamp(value).date() for value in metadata["test_dates"]]
comparison = pd.read_csv(ARTIFACTS / "model_comparison.csv")
tuning = pd.read_csv(ARTIFACTS / "tuning_results.csv")
prediction_files = {
    "HistGradientBoosting": "hgb_test_predictions.csv",
    "Same-hour-last-week baseline": "baseline_test_predictions.csv",
    "SARIMAX": "sarimax_test_predictions.csv",
}
prediction_frames = {
    name: pd.read_csv(ARTIFACTS / filename, parse_dates=["timestamp"])
    for name, filename in prediction_files.items()
}
known_timestamps = set(df["timestamp"])

selected_date = st.sidebar.date_input(
    "Choose a test day",
    value=dates[0],
    min_value=dates[0],
    max_value=dates[-1],
)
selected_model = st.sidebar.selectbox(
    "Forecast model",
    list(prediction_frames),
)
frame = prediction_frames[selected_model]
day = frame[frame["date"].astype(str) == str(selected_date)].copy()
if day.empty:
    st.warning("No forecast is available for this date.")
    st.stop()
day = day.sort_values("hour")

calendar_rows = df[df["timestamp"].dt.date == selected_date]
training_weather = df[df["timestamp"] < pd.Timestamp(metadata["split_date"])]
observed_conditions: list[str] = []
rare_condition_evidence: list[str] = []
weather_sit = set(calendar_rows["weathersit"].dropna().astype(int))

if not calendar_rows.empty and int(calendar_rows["holiday"].max()) == 1:
    observed_conditions.append("the date is marked as a holiday")
    holiday_dates = training_weather.loc[
        training_weather["holiday"] == 1, "dteday"
    ].nunique()
    rare_condition_evidence.append(
        f"the pre-test history contains {holiday_dates} holiday dates"
    )
if 3 in weather_sit:
    observed_conditions.append(
        "weather category 3 (light snow, light rain, or thunderstorm) was recorded"
    )
if 4 in weather_sit:
    observed_conditions.append(
        "weather category 4 (heavy rain, ice pellets, thunderstorm, mist, snow, or fog) was recorded"
    )
    severe_weather_hours = int((training_weather["weathersit"] == 4).sum())
    rare_condition_evidence.append(
        f"the pre-test history contains {severe_weather_hours} category-4 hourly observations"
    )

for column, label in [
    ("temp", "normalized temperature"),
    ("hum", "normalized humidity"),
    ("windspeed", "normalized wind speed"),
]:
    lower_bound = training_weather[column].quantile(0.01)
    upper_bound = training_weather[column].quantile(0.99)
    below = calendar_rows.loc[calendar_rows[column] < lower_bound, column]
    above = calendar_rows.loc[calendar_rows[column] > upper_bound, column]
    if not below.empty:
        observed_conditions.append(
            f"{label} fell below the pre-test 1st percentile ({lower_bound:.3f})"
        )
        rare_condition_evidence.append(f"the unusually low {label}")
    if not above.empty:
        observed_conditions.append(
            f"{label} exceeded the pre-test 99th percentile ({upper_bound:.3f}; "
            f"observed maximum {above.max():.3f})"
        )
        rare_condition_evidence.append(f"the unusually high {label}")

if observed_conditions:
    st.warning(
        "Retrospective unusual-day alert: "
        + "; ".join(observed_conditions)
        + ". These are observed test-period conditions, not day-ahead forecast inputs."
    )
    if rare_condition_evidence:
        st.caption(
            "The pre-test history may contain too few comparable examples "
            f"({'; '.join(rare_condition_evidence)}), so forecast reliability may be lower. "
            "No calibrated prediction intervals or statistical confidence scores are available."
        )
    elif 3 in weather_sit:
        category_3_rate = (training_weather["weathersit"] == 3).mean() * 100
        st.caption(
            "Category 3 was present in "
            f"{category_3_rate:.1f}% of pre-test hourly records, so it is not described as rare "
            "here. Weather is not a forecast input; this observed condition may help explain "
            "forecast error, and reliability may be lower for this date. This is a qualitative "
            "limitation, not a calibrated prediction interval."
        )
st.info(
    "Future weather is unavailable to the day-ahead forecasting system. The dataset contains "
    "observed weather only; these retrospective observations may explain forecast error but do "
    "not influence predictions."
)
st.caption(
    "Historical evidence covers 2011–2012 only; present-day demand and rare calendar patterns "
    "may differ."
)

known_actuals = day.dropna(subset=["actual"])
if len(known_actuals) < 24:
    st.warning(
        f"Actual rentals are recorded for {len(known_actuals)} of 24 hours on this date. "
        "Missing actuals are not treated as zero."
    )
fig = px.line(
    day,
    x="hour",
    y="prediction",
    markers=True,
    title=f"Hourly rentals — {selected_date}",
    labels={"prediction": "Predicted"},
)
fig.data[0].name = "Predicted"
fig.data[0].showlegend = True
fig.add_scatter(
    x=known_actuals["hour"],
    y=known_actuals["actual"],
    mode="lines+markers",
    name="Actual",
    showlegend=True,
)
fig.update_layout(
    xaxis_title="Hour of day",
    yaxis_title="Bike rentals",
    legend_title_text="",
    showlegend=True,
)
st.plotly_chart(fig, width="stretch")

metric_model = {
    "HistGradientBoosting": "HistGradientBoosting (selected)",
    "Same-hour-last-week baseline": "Same hour last week",
    "SARIMAX": "SARIMAX (1,0,0)x(1,0,0,24)",
}[selected_model]
metrics = comparison[comparison["model"] == metric_model].iloc[0]
first, second, third = st.columns(3)
first.metric("Test MAE", f"{metrics.MAE:.1f} rentals")
second.metric("Test RMSE", f"{metrics.RMSE:.1f} rentals")
third.metric("Forecast total", f"{day['prediction'].sum():,.0f} rentals")

peaks = day.nlargest(3, "prediction")[["hour", "prediction"]].sort_values(
    "prediction", ascending=False
)
st.subheader("Top 3 predicted peak hours")
peak_table = peaks.assign(hour=peaks["hour"].map(lambda hour: f"{int(hour):02d}:00"))
st.dataframe(
    peak_table.rename(columns={"hour": "Hour", "prediction": "Expected rentals"}),
    hide_index=True,
    width="stretch",
)

st.subheader("Model explanation")
if selected_model == "HistGradientBoosting":
    calendar = pd.Timestamp(selected_date)
    st.markdown("#### Calendar context")
    if calendar_rows.empty:
        st.warning("Calendar context is unavailable for this date.")
    else:
        first_calendar_row = calendar_rows.iloc[0]
        holiday_text = (
            "a holiday"
            if int(first_calendar_row["holiday"]) == 1
            else "not marked as a holiday"
        )
        workday_text = (
            "a working day"
            if int(first_calendar_row["workingday"]) == 1
            else "not marked as a working day"
        )
        st.markdown(
            f"Calendar context: {calendar.day_name()}, {calendar.strftime('%B')}; "
            f"{holiday_text} and {workday_text}. The model encodes weekday, month, hour, "
            "weekend/holiday status, and cyclical time patterns alongside prior rental demand."
        )

    history = DemandHistory.from_frame(
        df[df["timestamp"] < pd.Timestamp(selected_date)]
    )
    day_meta = {
        "holiday": int(calendar_rows.iloc[0]["holiday"]),
        "workingday": int(calendar_rows.iloc[0]["workingday"]),
    }
    hours = pd.date_range(pd.Timestamp(selected_date), periods=24, freq="h")
    features = pd.DataFrame(
        [make_feature_row(timestamp, day_meta, history) for timestamp in hours],
        columns=FEATURES,
    )
    fitted_model = model()
    model_predictions = np.maximum(0, fitted_model.predict(features))
    stored_predictions = day.set_index("hour")["prediction"].reindex(range(24)).to_numpy()
    if not np.allclose(model_predictions, stored_predictions, rtol=1e-5, atol=1e-4):
        st.warning(
            "The saved forecast and loaded model do not match. Re-run the pipeline before "
            "using its counterfactual explanation."
        )
    weekday_reference = metadata["explanation_reference_by_weekday_hour"].get(
        str(calendar.day_of_week)
    )
    if weekday_reference is None:
        st.warning("A pre-test historical reference is unavailable for this weekday.")
    else:
        reference = features.copy()
        for feature in DEMAND_FEATURES:
            reference[feature] = [
                float(weekday_reference[str(hour)][feature]) for hour in range(24)
            ]
        counterfactual_predictions = np.maximum(0, fitted_model.predict(reference))
        effects = model_predictions - counterfactual_predictions
        changed_hours = int(np.count_nonzero(np.abs(effects) > 1e-6))
        forecast_total = float(model_predictions.sum())
        reference_total = float(counterfactual_predictions.sum())
        total_change = forecast_total - reference_total
        direction = "higher" if total_change >= 0 else "lower"
        st.markdown("#### Day-level demand")
        st.markdown(
            f"The model forecasts about {forecast_total:,.0f} rentals. "
            f"Replacing the five historical-demand inputs with their same-weekday-and-hour medians "
            f"from pre-test training history gives {reference_total:,.0f}; the current demand "
            f"history makes the forecast {direction} by about {abs(total_change):,.0f} rentals. "
            "This is a model sensitivity check, not a causal effect."
        )
        st.caption(
            f"Counterfactual validation: the cited demand-history inputs changed the model "
            f"forecast in {changed_hours} of 24 hours."
        )
        if changed_hours == 0:
            st.warning(
                "Changing the cited demand-history inputs did not change this day's model "
                "forecasts; no demand-history effect is claimed for this date."
            )
        st.markdown("#### Peak-hour explanations")
        for _, row in peaks.iterrows():
            hour = int(row["hour"])
            effect = float(effects[hour])
            if abs(effect) <= 1e-6:
                explanation = (
                    "the counterfactual did not change this hour's estimate"
                )
            else:
                direction = "raise" if effect > 0 else "lower"
                explanation = (
                    f"the historical-demand inputs {direction} the estimate by about "
                    f"{abs(effect):.0f} rentals versus the pre-test weekday reference"
                )
            st.write(
                f"- **{hour:02d}:00:** about {row['prediction']:,.0f} rentals expected; "
                f"{explanation}."
            )
        st.caption(
            "The counterfactual changes correlated demand features together, so its difference "
            "is not a causal attribution. Weather is excluded because future weather is unknown."
        )
elif selected_model == "Same-hour-last-week baseline":
    st.markdown("#### Day-level demand")
    st.markdown(
        "This seasonal-naive baseline copies each hour from the same "
        "hour seven days earlier. If that timestamp is unavailable, it uses the most recent "
        "earlier observation at the same hour, then the prior-history mean as a final fallback. "
        "It does not learn calendar or weather effects."
    )
    st.markdown("#### Peak-hour sources")
    for _, row in peaks.iterrows():
        hour = int(row["hour"])
        timestamp = pd.Timestamp(selected_date) + pd.Timedelta(hours=hour)
        source = timestamp - pd.Timedelta(days=7)
        if source in known_timestamps:
            source_description = f"copied from {source:%Y-%m-%d %H}:00"
        else:
            source_description = (
                "uses the baseline's earlier-history fallback because last week's hour is missing"
            )
        st.write(
            f"- **{hour:02d}:00:** {row['prediction']:,.0f} rentals, {source_description}."
        )
elif selected_model == "SARIMAX":
    st.markdown("#### Day-level demand")
    st.markdown(
        "SARIMAX forecasts from the pre-test hourly rental series using autoregressive and "
        "24-hour seasonal structure. The filter receives each completed test day only after "
        "its full forecast has been issued. This univariate model does not use holiday/calendar "
        "or weather inputs."
    )
    st.markdown("#### Peak-hour expectations")
    for _, row in peaks.iterrows():
        st.write(
            f"- **{int(row['hour']):02d}:00:** {row['prediction']:,.0f} rentals expected "
            "from the fitted hourly and daily seasonal demand pattern."
        )

peak_hour = int(peaks.iloc[0]["hour"])
st.subheader("Operator recommendation")
st.write(
    f"Prioritise station checks and bike availability before the expected peak around "
    f"**{peak_hour:02d}:00**. Use local station-level observations before moving inventory; "
    "this dataset contains city-wide totals, not station-level demand."
)

with st.expander("Model comparison and tuning"):
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.write("HistGradientBoosting validation tuning (completed before the final test window):")
    st.dataframe(tuning, hide_index=True, width="stretch")
    st.caption(
        "All test metrics use only hours with recorded actual rentals. The final 28 calendar "
        f"days contain {metadata['test_observations']} known actuals across "
        f"{metadata['test_forecast_hours']} hourly forecast slots."
    )
