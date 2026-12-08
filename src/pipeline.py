from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "hour.csv"
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

FEATURES = [
    "hour", "weekday", "month", "dayofyear", "is_weekend", "is_holiday",
    "is_workingday", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "lag_24", "lag_168", "lag_336", "mean_prev_24", "mean_prev_168"
]
DEMAND_FEATURES = [
    "lag_24", "lag_168", "lag_336", "mean_prev_24", "mean_prev_168"
]


class DemandHistory:
    """Chronological demand lookup with O(1) lags and prefix-sum windows."""

    def __init__(self) -> None:
        self.timestamps: list[pd.Timestamp] = []
        self.prefix_sums = [0.0]
        self.values_by_timestamp: dict[pd.Timestamp, float] = {}
        self.values_by_hour: dict[int, deque[float]] = {}
        self.recent_values: deque[float] = deque(maxlen=24)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> DemandHistory:
        history = cls()
        ordered = frame.sort_values("timestamp")
        for row in ordered[["timestamp", "cnt"]].itertuples(index=False):
            history.add(row.timestamp, row.cnt)
        return history

    @classmethod
    def from_mapping(cls, values: Mapping[pd.Timestamp, float]) -> DemandHistory:
        history = cls()
        for timestamp, value in sorted(values.items()):
            history.add(timestamp, value)
        return history

    def add(self, timestamp: pd.Timestamp, value: float) -> None:
        timestamp = pd.Timestamp(timestamp)
        if self.timestamps and timestamp <= self.timestamps[-1]:
            raise ValueError("Demand history must be added in strictly increasing timestamp order.")
        value = float(value)
        self.timestamps.append(timestamp)
        self.prefix_sums.append(self.prefix_sums[-1] + value)
        self.values_by_timestamp[timestamp] = value
        self.values_by_hour.setdefault(timestamp.hour, deque(maxlen=8)).append(value)
        self.recent_values.append(value)

    def value_at(self, timestamp: pd.Timestamp) -> float | None:
        return self.values_by_timestamp.get(pd.Timestamp(timestamp))

    def mean_between(self, start: pd.Timestamp, end: pd.Timestamp) -> float | None:
        left = int(self._search(start))
        right = int(self._search(end))
        if left == right:
            return None
        return (self.prefix_sums[right] - self.prefix_sums[left]) / (right - left)

    def fallback(self, hour: int) -> float:
        same_hour = self.values_by_hour.get(hour)
        if same_hour:
            return float(np.mean(same_hour))
        if self.recent_values:
            return float(np.mean(self.recent_values))
        return 0.0

    def latest_same_hour(self, hour: int) -> float | None:
        values = self.values_by_hour.get(hour)
        return values[-1] if values else None

    def mean_all(self) -> float:
        count = len(self.timestamps)
        return self.prefix_sums[-1] / count if count else float("nan")

    def _search(self, timestamp: pd.Timestamp) -> int:
        from bisect import bisect_left

        return bisect_left(self.timestamps, pd.Timestamp(timestamp))


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError("hour.csv not found. Run: python download_data.py")
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    # Realised weather is excluded because it is not known at day-ahead forecast time.
    return df


def _group_by_day(df: pd.DataFrame) -> dict[object, pd.DataFrame]:
    return {
        day: day_frame
        for day, day_frame in df.groupby(df["timestamp"].dt.date, sort=True)
    }


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create each date's 24 feature rows before adding that date's counts."""
    rows = []
    history = DemandHistory()
    for _, day_frame in _group_by_day(df.sort_values("timestamp")).items():
        first = day_frame.iloc[0]
        day_meta = {
            "holiday": int(first["holiday"]),
            "workingday": int(first["workingday"]),
        }
        for row in day_frame.itertuples(index=False):
            rows.append({
                "timestamp": row.timestamp,
                **make_feature_row(row.timestamp, day_meta, history),
            })
        for row in day_frame[["timestamp", "cnt"]].itertuples(index=False):
            history.add(row.timestamp, row.cnt)
    return pd.DataFrame(rows, columns=["timestamp", *FEATURES])


def scores(actual: pd.Series, pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(actual, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
    }


def make_feature_row(
    ts: pd.Timestamp,
    day_meta: Mapping[str, int],
    history: Mapping[pd.Timestamp, float] | DemandHistory,
) -> dict[str, float | int]:
    ts = pd.Timestamp(ts)
    if not isinstance(history, DemandHistory):
        history = DemandHistory.from_mapping(history)

    hour = ts.hour
    weekday = ts.day_of_week
    fallback = history.fallback(hour)

    def lag(hours: int) -> float:
        value = history.value_at(ts - pd.Timedelta(hours=hours))
        return fallback if value is None else value

    mean_prev_24 = history.mean_between(ts - pd.Timedelta(hours=24), ts)
    mean_prev_168 = history.mean_between(ts - pd.Timedelta(hours=168), ts)
    return {
        "hour": hour,
        "weekday": weekday,
        "month": ts.month,
        "dayofyear": ts.day_of_year,
        "is_weekend": int(weekday >= 5),
        "is_holiday": int(day_meta["holiday"]),
        "is_workingday": int(day_meta["workingday"]),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "dow_sin": np.sin(2 * np.pi * weekday / 7),
        "dow_cos": np.cos(2 * np.pi * weekday / 7),
        "lag_24": lag(24),
        "lag_168": lag(168),
        "lag_336": lag(336),
        "mean_prev_24": fallback if mean_prev_24 is None else mean_prev_24,
        "mean_prev_168": fallback if mean_prev_168 is None else mean_prev_168,
    }


def daily_rolling_predictions(
    df: pd.DataFrame,
    model: HistGradientBoostingRegressor,
    dates: list[object],
    day_groups: Mapping[object, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    if not dates:
        return pd.DataFrame(columns=["date", "timestamp", "hour", "prediction", "actual"])
    if day_groups is None:
        day_groups = _group_by_day(df)
    first_test_day = pd.Timestamp(dates[0])
    history = DemandHistory.from_frame(df[df["timestamp"] < first_test_day])
    output = []

    for day in dates:
        day_rows = day_groups.get(day)
        if day_rows is None or day_rows.empty:
            continue
        first = day_rows.iloc[0]
        day_meta = {
            "holiday": int(first["holiday"]),
            "workingday": int(first["workingday"]),
        }
        hours = pd.date_range(pd.Timestamp(day), periods=24, freq="h")
        features = pd.DataFrame(
            [make_feature_row(ts, day_meta, history) for ts in hours],
            columns=FEATURES,
        )
        predictions = np.maximum(0, model.predict(features))
        actuals = day_rows.set_index("timestamp")["cnt"]
        for timestamp, prediction in zip(hours, predictions):
            output.append({
                "date": str(day),
                "timestamp": timestamp,
                "hour": timestamp.hour,
                "prediction": float(prediction),
                "actual": actuals.get(timestamp, np.nan),
            })
        # No actual from this date enters history until all 24 predictions exist.
        for row in day_rows[["timestamp", "cnt"]].itertuples(index=False):
            history.add(row.timestamp, row.cnt)
    return pd.DataFrame(output)


def baseline_predictions(
    df: pd.DataFrame,
    dates: list[object],
    day_groups: Mapping[object, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    if not dates:
        return pd.DataFrame(columns=["date", "timestamp", "hour", "prediction", "actual"])
    if day_groups is None:
        day_groups = _group_by_day(df)
    history = DemandHistory.from_frame(df[df["timestamp"] < pd.Timestamp(dates[0])])
    output = []

    for day in dates:
        day_rows = day_groups.get(day)
        actuals = (
            day_rows.set_index("timestamp")["cnt"]
            if day_rows is not None
            else pd.Series(dtype=float)
        )
        for timestamp in pd.date_range(pd.Timestamp(day), periods=24, freq="h"):
            prediction = history.value_at(timestamp - pd.Timedelta(days=7))
            if prediction is None:
                prediction = history.latest_same_hour(timestamp.hour)
            if prediction is None:
                prediction = history.mean_all()
            output.append({
                "date": str(day),
                "timestamp": timestamp,
                "hour": timestamp.hour,
                "prediction": float(prediction),
                "actual": actuals.get(timestamp, np.nan),
            })
        if day_rows is not None:
            for row in day_rows[["timestamp", "cnt"]].itertuples(index=False):
                history.add(row.timestamp, row.cnt)
    return pd.DataFrame(output)


def run_experiment() -> None:
    pipeline_start = time.perf_counter()
    df = load_data()
    day_groups = _group_by_day(df)
    dates = sorted(day_groups)
    test_dates = dates[-28:]
    split_date = pd.Timestamp(test_dates[0])
    train = df[df["timestamp"] < split_date].copy()

    # Features for the held-out period are unnecessary: all fitting and tuning
    # uses pre-test rows, and test features are generated in daily rolling order.
    feat_train = make_features(train).merge(
        train[["timestamp", "cnt"]], on="timestamp", validate="one_to_one"
    )
    train_dates = sorted(day for day in dates if pd.Timestamp(day) < split_date)
    val_dates = train_dates[-14:]
    val_start = pd.Timestamp(val_dates[0])
    tune_train = feat_train[feat_train["timestamp"] < val_start]
    tune_val = feat_train[feat_train["timestamp"] >= val_start]
    configs = [
        {
            "name": "HGB · compact",
            "max_iter": 120,
            "max_leaf_nodes": 15,
            "l2_regularization": 1.0,
        },
        {
            "name": "HGB · deeper",
            "max_iter": 200,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0,
        },
        {
            "name": "HGB · regularized",
            "max_iter": 200,
            "max_leaf_nodes": 15,
            "l2_regularization": 5.0,
        },
    ]

    tuning_rows = []
    for config in configs:
        started = time.perf_counter()
        model = HistGradientBoostingRegressor(
            max_iter=config["max_iter"],
            max_leaf_nodes=config["max_leaf_nodes"],
            l2_regularization=config["l2_regularization"],
            learning_rate=0.08,
            random_state=42,
        )
        model.fit(tune_train[FEATURES], tune_train["cnt"])
        validation_prediction = model.predict(tune_val[FEATURES])
        tuning_rows.append({
            **config,
            **scores(tune_val["cnt"], validation_prediction),
            "validation_observations": int(tune_val["cnt"].notna().sum()),
            "runtime_seconds": time.perf_counter() - started,
        })

    best_config = min(tuning_rows, key=lambda row: (row["MAE"], row["RMSE"]))
    final_model = HistGradientBoostingRegressor(
        max_iter=best_config["max_iter"],
        max_leaf_nodes=best_config["max_leaf_nodes"],
        l2_regularization=best_config["l2_regularization"],
        learning_rate=0.08,
        random_state=42,
    )
    started = time.perf_counter()
    final_model.fit(feat_train[FEATURES], feat_train["cnt"])
    hgb = daily_rolling_predictions(df, final_model, test_dates, day_groups)
    hgb_runtime = time.perf_counter() - started

    started = time.perf_counter()
    baseline = baseline_predictions(df, test_dates, day_groups)
    baseline_runtime = time.perf_counter() - started

    # Reindexing preserves missing hours as NaN for the classical state-space fit.
    started = time.perf_counter()
    train_hourly = train.set_index("timestamp")["cnt"].asfreq("h")
    sarimax = SARIMAX(
        train_hourly,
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
        raise RuntimeError("SARIMAX did not converge; refusing to report its test metrics.")

    sarimax_rows = []
    for day in test_dates:
        start_day = pd.Timestamp(day)
        forecast_hours = pd.date_range(start_day, periods=24, freq="h")
        forecast = sarimax.get_forecast(steps=24).predicted_mean.to_numpy()
        day_rows = day_groups[day]
        actuals = day_rows.set_index("timestamp")["cnt"].reindex(forecast_hours)
        for timestamp, prediction, actual in zip(forecast_hours, forecast, actuals):
            sarimax_rows.append({
                "date": str(day),
                "timestamp": timestamp,
                "hour": timestamp.hour,
                "prediction": max(0.0, float(prediction)),
                "actual": actual,
            })
        # extend filters only new observations; it does not refit historical data.
        sarimax = sarimax.extend(actuals)
    sarimax_runtime = time.perf_counter() - started

    def evaluate(frame: pd.DataFrame) -> dict[str, float | int]:
        known = frame.dropna(subset=["actual"])
        return {
            **scores(known["actual"], known["prediction"].to_numpy()),
            "test_observations": int(len(known)),
        }

    sarimax_frame = pd.DataFrame(sarimax_rows)
    comparison = [
        {
            "model": "Same hour last week",
            **evaluate(baseline),
            "runtime_seconds": baseline_runtime,
            "notes": "Seasonal-naive benchmark; exact prior-week hour with earlier-history fallback",
        },
        {
            "model": "HistGradientBoosting (selected)",
            **evaluate(hgb),
            "runtime_seconds": hgb_runtime,
            "notes": "Calendar + past demand; no future weather",
        },
        {
            "model": "SARIMAX (1,0,0)x(1,0,0,24)",
            **evaluate(sarimax_frame),
            "runtime_seconds": sarimax_runtime,
            "notes": "Converged seasonal autoregressive state-space model; missing hours retained; daily filter extension",
        },
    ]

    expected_test_hours = pd.date_range(
        split_date,
        pd.Timestamp(test_dates[-1]) + pd.Timedelta(hours=23),
        freq="h",
    )
    observed_test_hours = pd.DatetimeIndex(
        df.loc[df["timestamp"].dt.date.isin(test_dates), "timestamp"]
    )
    reference_by_weekday_hour: dict[str, dict[str, dict[str, float]]] = {}
    grouped_references = feat_train.groupby(["weekday", "hour"])[DEMAND_FEATURES].median()
    for (weekday, hour), values in grouped_references.iterrows():
        reference_by_weekday_hour.setdefault(str(int(weekday)), {})[str(int(hour))] = {
            feature: float(values[feature]) for feature in DEMAND_FEATURES
        }
    metadata = {
        "test_dates": [str(day) for day in test_dates],
        "split_date": str(split_date.date()),
        "validation_dates": [str(day) for day in val_dates],
        "selected_config": best_config,
        "features": FEATURES,
        "explanation_reference_by_weekday_hour": reference_by_weekday_hour,
        "dataset_observations": int(len(df)),
        "test_forecast_hours": int(len(expected_test_hours)),
        "test_observations": int(observed_test_hours.nunique()),
        "missing_test_hours": int(len(expected_test_hours.difference(observed_test_hours))),
        "sarimax_fit_converged": sarimax_converged,
        "sarimax_order": [1, 0, 0],
        "sarimax_seasonal_order": [1, 0, 0, 24],
        "weather_policy": "Observed weather excluded; no archived forecast is supplied.",
    }

    baseline.to_csv(ARTIFACTS / "baseline_test_predictions.csv", index=False)
    hgb.to_csv(ARTIFACTS / "hgb_test_predictions.csv", index=False)
    sarimax_frame.to_csv(ARTIFACTS / "sarimax_test_predictions.csv", index=False)
    pd.DataFrame(comparison).to_csv(ARTIFACTS / "model_comparison.csv", index=False)
    pd.DataFrame(tuning_rows).to_csv(ARTIFACTS / "tuning_results.csv", index=False)
    joblib.dump(final_model, ARTIFACTS / "best_model.joblib")
    with (ARTIFACTS / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    total_runtime = time.perf_counter() - pipeline_start
    comparison_frame = pd.DataFrame(comparison)
    print(comparison_frame.to_string(index=False))
    print("\nValidation tuning:\n", pd.DataFrame(tuning_rows).to_string(index=False))
    print(f"\nObserved test rentals: {metadata['test_observations']} / {metadata['test_forecast_hours']} forecast hours")
    print(f"Missing test hours: {metadata['missing_test_hours']}")
    print(f"SARIMAX converged: {sarimax_converged}")
    print(f"Total pipeline runtime: {total_runtime:.2f} seconds")
    print(f"Artifacts saved to {ARTIFACTS}")


if __name__ == "__main__":
    run_experiment()
