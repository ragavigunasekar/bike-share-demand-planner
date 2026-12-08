from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.pipeline import (
    ARTIFACTS,
    FEATURES,
    _group_by_day,
    baseline_predictions,
    daily_rolling_predictions,
    load_data,
    make_features,
    scores,
)


TUNING_OUTPUT = ARTIFACTS / "model_selection_tuning.csv"
VALIDATION_OUTPUT = ARTIFACTS / "model_selection_validation.csv"

HGB_CONFIGS = [
    {
        "name": "HGB compact",
        "max_iter": 120,
        "max_leaf_nodes": 15,
        "l2_regularization": 1.0,
    },
    {
        "name": "HGB deeper",
        "max_iter": 200,
        "max_leaf_nodes": 31,
        "l2_regularization": 1.0,
    },
    {
        "name": "HGB regularized",
        "max_iter": 200,
        "max_leaf_nodes": 15,
        "l2_regularization": 5.0,
    },
]


def _known_scores(frame: pd.DataFrame) -> dict[str, float | int]:
    known = frame.dropna(subset=["actual"])
    if known.empty:
        raise ValueError("Validation period contains no known actual rental counts.")
    if not np.isfinite(known["prediction"].to_numpy()).all():
        raise ValueError("A model produced non-finite validation predictions.")
    return {
        **scores(known["actual"], known["prediction"].to_numpy()),
        "validation_observations": int(len(known)),
    }


def run_validation_comparison() -> None:
    metadata = json.loads((ARTIFACTS / "metadata.json").read_text(encoding="utf-8"))
    test_start = pd.Timestamp(metadata["split_date"])

    # Reserve Oct 23-Nov 5 for HGB configuration choice and Nov 6-Nov 19
    # for the model-family comparison. Both periods end before final tuning
    # (Nov 20-Dec 3) and the untouched test period (Dec 4-Dec 31).
    validation_start = test_start - pd.Timedelta(days=28)
    validation_end_exclusive = test_start - pd.Timedelta(days=14)
    tuning_start = validation_start - pd.Timedelta(days=14)
    tuning_dates = list(
        pd.date_range(tuning_start, validation_start - pd.Timedelta(days=1), freq="D").date
    )
    validation_dates = list(
        pd.date_range(
            validation_start,
            validation_end_exclusive - pd.Timedelta(days=1),
            freq="D",
        ).date
    )

    source = load_data()
    validation_data = source[source["timestamp"] < validation_end_exclusive].copy()
    del source
    if validation_data.empty or validation_data["timestamp"].max() >= validation_end_exclusive:
        raise ValueError("Validation data crosses its exclusive end date.")
    if validation_end_exclusive > test_start:
        raise ValueError("Validation overlaps the final test period.")

    day_groups = _group_by_day(validation_data)
    if any(day not in day_groups for day in [*tuning_dates, *validation_dates]):
        raise ValueError("A requested tuning or model-validation date is absent from the data.")
    if max(validation_dates) >= test_start.date():
        raise ValueError("A validation date overlaps the final test period.")

    tuning_train = validation_data[
        validation_data["timestamp"] < tuning_start
    ].copy()
    tuning_features = make_features(tuning_train).merge(
        tuning_train[["timestamp", "cnt"]],
        on="timestamp",
        validate="one_to_one",
    )

    tuning_rows = []
    for config in HGB_CONFIGS:
        started = time.perf_counter()
        candidate = HistGradientBoostingRegressor(
            max_iter=config["max_iter"],
            max_leaf_nodes=config["max_leaf_nodes"],
            l2_regularization=config["l2_regularization"],
            learning_rate=0.08,
            random_state=42,
        )
        candidate.fit(tuning_features[FEATURES], tuning_features["cnt"])
        rolling = daily_rolling_predictions(
            validation_data,
            candidate,
            tuning_dates,
            day_groups,
        )
        tuning_rows.append({
            **config,
            "tuning_start": str(tuning_start.date()),
            "tuning_end": str((validation_start - pd.Timedelta(days=1)).date()),
            **_known_scores(rolling),
            "runtime_seconds": time.perf_counter() - started,
        })

    selected_config = min(tuning_rows, key=lambda row: (row["MAE"], row["RMSE"]))
    family_train = validation_data[
        validation_data["timestamp"] < validation_start
    ].copy()
    family_features = make_features(family_train).merge(
        family_train[["timestamp", "cnt"]],
        on="timestamp",
        validate="one_to_one",
    )

    comparison_rows = []

    started = time.perf_counter()
    hgb = HistGradientBoostingRegressor(
        max_iter=selected_config["max_iter"],
        max_leaf_nodes=selected_config["max_leaf_nodes"],
        l2_regularization=selected_config["l2_regularization"],
        learning_rate=0.08,
        random_state=42,
    )
    hgb.fit(family_features[FEATURES], family_features["cnt"])
    hgb_predictions = daily_rolling_predictions(
        validation_data,
        hgb,
        validation_dates,
        day_groups,
    )
    comparison_rows.append({
        "model": "HistGradientBoosting",
        **_known_scores(hgb_predictions),
        "runtime_seconds": time.perf_counter() - started,
        "validation_start": str(validation_start.date()),
        "validation_end": str(validation_dates[-1]),
        "training_end_exclusive": str(validation_start.date()),
        "configuration": selected_config["name"],
        "notes": "Configuration selected on the earlier rolling tuning window.",
    })

    started = time.perf_counter()
    baseline = baseline_predictions(
        validation_data,
        validation_dates,
        day_groups,
    )
    comparison_rows.append({
        "model": "Same hour last week",
        **_known_scores(baseline),
        "runtime_seconds": time.perf_counter() - started,
        "validation_start": str(validation_start.date()),
        "validation_end": str(validation_dates[-1]),
        "training_end_exclusive": str(validation_start.date()),
        "configuration": "Exact 7-day lag with existing earlier-history fallback",
        "notes": "Forecast every validation day, then reveal its actuals for the next day.",
    })

    started = time.perf_counter()
    hourly_train = family_train.set_index("timestamp")["cnt"].asfreq("h")
    sarimax = SARIMAX(
        hourly_train,
        order=(1, 0, 0),
        seasonal_order=(1, 0, 0, 24),
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
        simple_differencing=True,
        concentrate_scale=False,
    ).fit(disp=False, maxiter=40)
    sarimax_converged = bool(sarimax.mle_retvals.get("converged", False))
    if not sarimax_converged:
        raise RuntimeError(
            "Validation SARIMAX did not converge; refusing to report its comparison metrics."
        )

    sarimax_rows = []
    for day in validation_dates:
        forecast_hours = pd.date_range(pd.Timestamp(day), periods=24, freq="h")
        forecast = sarimax.get_forecast(steps=24).predicted_mean.to_numpy()
        actuals = day_groups[day].set_index("timestamp")["cnt"].reindex(forecast_hours)
        for timestamp, prediction, actual in zip(forecast_hours, forecast, actuals):
            sarimax_rows.append({
                "date": str(day),
                "timestamp": timestamp,
                "hour": timestamp.hour,
                "prediction": max(0.0, float(prediction)),
                "actual": actual,
            })
        sarimax = sarimax.extend(actuals)
    sarimax_predictions = pd.DataFrame(sarimax_rows)
    comparison_rows.append({
        "model": "SARIMAX (1,0,0)x(1,0,0,24)",
        **_known_scores(sarimax_predictions),
        "runtime_seconds": time.perf_counter() - started,
        "validation_start": str(validation_start.date()),
        "validation_end": str(validation_dates[-1]),
        "training_end_exclusive": str(validation_start.date()),
        "configuration": "Converged seasonal autoregressive state-space model",
        "notes": "Fit before validation; filter extended after each complete 24-hour forecast.",
    })

    comparison = pd.DataFrame(comparison_rows)
    selected_model = comparison.sort_values(
        ["MAE", "RMSE"], ascending=[True, True]
    ).iloc[0]["model"]
    comparison["selected_by_validation"] = comparison["model"] == selected_model
    comparison["final_test_start_date"] = str(test_start.date())
    tuning = pd.DataFrame(tuning_rows)
    tuning["family_validation_start"] = str(validation_start.date())
    tuning["family_validation_end"] = str(validation_dates[-1])

    tuning.to_csv(TUNING_OUTPUT, index=False)
    comparison.to_csv(VALIDATION_OUTPUT, index=False)

    print(
        f"HGB config tuning: {tuning_dates[0]} through {tuning_dates[-1]} "
        f"(training strictly before {tuning_start.date()})"
    )
    print(
        f"Model-family validation: {validation_dates[0]} through {validation_dates[-1]} "
        f"(training strictly before {validation_start.date()})"
    )
    print(f"Final test remains untouched from {test_start.date()} onward.")
    print("\nHGB tuning results:\n", tuning.to_string(index=False))
    print("\nModel-family validation:\n", comparison.to_string(index=False))
    print(f"\nSelected by validation MAE (RMSE tie-break): {selected_model}")
    print(f"Saved separate validation outputs to {ARTIFACTS}")


if __name__ == "__main__":
    run_validation_comparison()
