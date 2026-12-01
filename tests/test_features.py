"""Automated tests for VoltPredict Phase 2 feature engineering, ML training, and recursive forecasting."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features import (
    FEATURE_COLUMNS,
    MIN_HISTORY_HOURS,
    NaivePersistence24hRegressor,
    build_single_step_features,
    create_features,
    recursive_forecast,
)
from src.train import chronological_split, compute_metrics, run_training


def _make_synthetic_hourly_grid_data(hours: int = 240, start: str = "2020-01-01T00:00:00Z") -> pd.DataFrame:
    """Build deterministic hourly demand with realistic daily and weekly patterns for testing."""
    timestamps = pd.date_range(start=start, periods=hours, freq="1h", tz="UTC")
    idx = np.arange(hours, dtype=float)
    daily_cycle = 8000.0 * np.sin(2.0 * math.pi * (idx % 24) / 24.0)
    weekly_cycle = 4000.0 * np.cos(2.0 * math.pi * (idx % 168) / 168.0)
    trend = 5.0 * idx
    load_mw = 50000.0 + daily_cycle + weekly_cycle + trend
    return pd.DataFrame(
        {
            "timestamp": timestamps.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "load_mw": np.round(load_mw, 3),
        }
    )


def test_create_features_outputs_expected_columns_and_exact_values() -> None:
    """Feature engineering should produce all 9 required features with exact lag & rolling values."""
    df = _make_synthetic_hourly_grid_data(hours=200)
    feat_df = create_features(df, drop_na=True)

    # First 168 rows are dropped for warmup
    assert len(feat_df) == 200 - MIN_HISTORY_HOURS
    assert list(feat_df.columns) == ["timestamp", "load_mw", *FEATURE_COLUMNS]
    assert not feat_df.isna().any().any()

    # Check the very first output row (corresponds to index 168 in raw df)
    first_row = feat_df.iloc[0]
    raw_loads = df["load_mw"].to_numpy(dtype=float)

    assert first_row["lag_1h"] == pytest.approx(raw_loads[167])
    assert first_row["lag_24h"] == pytest.approx(raw_loads[144])
    assert first_row["lag_168h"] == pytest.approx(raw_loads[0])
    assert first_row["rolling_mean_24h"] == pytest.approx(np.mean(raw_loads[144:168]))
    assert first_row["rolling_std_24h"] == pytest.approx(np.std(raw_loads[144:168], ddof=1))


def test_no_future_data_leakage_in_features() -> None:
    """Mutating load_mw at time t MUST NOT change ANY feature computed for time <= t."""
    base_df = _make_synthetic_hourly_grid_data(hours=220)
    mutated_df = base_df.copy()

    # Perturb load at index 200 by +50,000 MW
    mutation_idx = 200
    mutated_df.loc[mutation_idx, "load_mw"] += 50000.0

    base_feats = create_features(base_df, drop_na=True)
    mutated_feats = create_features(mutated_df, drop_na=True)

    # Row position of mutation_idx inside dropped feature table is mutation_idx - 168 = 32
    feat_pos = mutation_idx - MIN_HISTORY_HOURS

    # Every feature at index <= feat_pos (including feat_pos itself!) must be bit-for-bit identical
    pd.testing.assert_frame_equal(
        base_feats.iloc[: feat_pos + 1][FEATURE_COLUMNS],
        mutated_feats.iloc[: feat_pos + 1][FEATURE_COLUMNS],
    )

    # The very next hour (feat_pos + 1) SHOULD see the changed lag_1h and rolling_mean_24h
    assert mutated_feats.iloc[feat_pos + 1]["lag_1h"] == pytest.approx(
        base_feats.iloc[feat_pos + 1]["lag_1h"] + 50000.0
    )
    assert mutated_feats.iloc[feat_pos + 1]["rolling_mean_24h"] > base_feats.iloc[feat_pos + 1]["rolling_mean_24h"]


def test_cyclical_hour_and_calendar_features() -> None:
    """Sine/cosine hour encoding should preserve 24-hour continuity and accurate weekend flags."""
    df = _make_synthetic_hourly_grid_data(hours=240, start="2020-01-01T00:00:00Z")
    feat_df = create_features(df, drop_na=True)

    # sin^2 + cos^2 == 1 everywhere
    unit_circle = feat_df["hour_sin"] ** 2 + feat_df["hour_cos"] ** 2
    assert np.allclose(unit_circle.to_numpy(), 1.0)

    # Check hour 23 and hour 0 are adjacent on the unit circle (distance < 0.3)
    h0 = feat_df[feat_df["timestamp"].dt.hour == 0].iloc[0]
    h23 = feat_df[feat_df["timestamp"].dt.hour == 23].iloc[0]
    dist = math.hypot(h0["hour_sin"] - h23["hour_sin"], h0["hour_cos"] - h23["hour_cos"])
    assert dist == pytest.approx(2.0 * math.sin(math.pi / 24.0), abs=1e-6)

    # Check weekend indicator matches Saturday (5) and Sunday (6)
    expected_weekend = (feat_df["day_of_week"] >= 5).astype(int)
    assert (feat_df["is_weekend"] == expected_weekend).all()


def test_training_and_serving_feature_parity() -> None:
    """Online build_single_step_features must match offline create_features exactly."""
    df = _make_synthetic_hourly_grid_data(hours=210)
    batch_feats = create_features(df, drop_na=True)

    raw_loads = df["load_mw"].to_numpy(dtype=float)
    raw_ts = pd.to_datetime(df["timestamp"], utc=True)

    for raw_idx in [168, 180, 209]:
        online = build_single_step_features(raw_loads[:raw_idx], raw_ts.iloc[raw_idx])
        batch_row = batch_feats.iloc[raw_idx - MIN_HISTORY_HOURS]
        for col in FEATURE_COLUMNS:
            assert online[col] == pytest.approx(float(batch_row[col]), rel=1e-9, abs=1e-9)


def test_recursive_forecast_feeds_predictions_back_step_by_step() -> None:
    """Genuine recursive forecasting must pass step h's prediction into step h+1's lag_1h."""

    class IncrementByTenModel:
        def predict(self, X: pd.DataFrame) -> np.ndarray:
            return X["lag_1h"].to_numpy(dtype=float) + 10.0

    history = [40000.0 + i for i in range(MIN_HISTORY_HOURS)]
    last_val = history[-1]

    forecast_df = recursive_forecast(
        model=IncrementByTenModel(),
        history_loads=history,
        last_timestamp="2020-01-08T00:00:00Z",
        horizon=24,
    )

    assert len(forecast_df) == 24
    expected = [last_val + 10.0 * step for step in range(1, 25)]
    assert np.allclose(forecast_df["predicted_load_mw"].to_numpy(), expected)
    assert forecast_df["timestamp"].iloc[0] == pd.Timestamp("2020-01-08T01:00:00Z")
    assert forecast_df["timestamp"].iloc[-1] == pd.Timestamp("2020-01-09T00:00:00Z")


def test_recursive_forecast_validates_inputs() -> None:
    """Short history, negative loads, or invalid horizons must raise ValueError."""
    baseline = NaivePersistence24hRegressor()
    baseline.fit(pd.DataFrame({"lag_24h": [50000.0]}), np.array([50000.0]))

    with pytest.raises(ValueError, match="168"):
        recursive_forecast(baseline, [50000.0] * 50, "2020-01-08T00:00:00Z", horizon=24)

    bad_history = [50000.0] * MIN_HISTORY_HOURS
    bad_history[10] = -100.0
    with pytest.raises(ValueError, match="positive"):
        recursive_forecast(baseline, bad_history, "2020-01-08T00:00:00Z", horizon=24)

    with pytest.raises(ValueError, match="horizon"):
        recursive_forecast(baseline, [50000.0] * MIN_HISTORY_HOURS, "2020-01-08T00:00:00Z", horizon=0)


def test_chronological_split_preserves_order_with_no_overlap() -> None:
    """Train, validation, and test splits must be strictly chronological and non-overlapping."""
    df = _make_synthetic_hourly_grid_data(hours=400)
    feat_df = create_features(df, drop_na=True)

    train_df, val_df, test_df = chronological_split(feat_df, train_ratio=0.70, val_ratio=0.15)

    assert len(train_df) + len(val_df) + len(test_df) == len(feat_df)
    assert train_df["timestamp"].max() < val_df["timestamp"].min()
    assert val_df["timestamp"].max() < test_df["timestamp"].min()


def test_compute_metrics_accuracy() -> None:
    """MAE, RMSE, and MAPE should match exact hand-calculated values."""
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 180.0])

    metrics = compute_metrics(y_true, y_pred)

    # Abs errors: 10, 20 -> MAE = 15
    # Squared errors: 100, 400 -> mean = 250 -> RMSE = sqrt(250) = 15.811
    # Pct errors: 10%, 10% -> MAPE = 10%
    assert metrics["mae_mw"] == pytest.approx(15.0)
    assert metrics["rmse_mw"] == pytest.approx(math.sqrt(250.0), abs=1e-3)
    assert metrics["mape_pct"] == pytest.approx(10.0)


def test_end_to_end_training_pipeline_saves_artifacts(tmp_path: Path) -> None:
    """End-to-end training on synthetic hourly data should save model, metrics, and chart."""
    csv_path = tmp_path / "grid_load_clean.csv"
    artifacts_dir = tmp_path / "artifacts"

    df = _make_synthetic_hourly_grid_data(hours=700)
    df.to_csv(csv_path, index=False)

    metrics = run_training(
        data_path=csv_path,
        artifacts_dir=artifacts_dir,
        recursive_eval_windows=3,
    )

    model_path = artifacts_dir / "model.joblib"
    metrics_path = artifacts_dir / "metrics.json"
    plot_path = artifacts_dir / "forecast_vs_actual.png"

    assert model_path.exists() and model_path.stat().st_size > 0
    assert metrics_path.exists() and metrics_path.stat().st_size > 0
    assert plot_path.exists() and plot_path.stat().st_size > 0

    saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved_metrics["best_model"] in {
        "naive_24h_persistence",
        "ridge_regression",
        "lightgbm_regressor",
    }
    assert set(saved_metrics["validation_metrics"].keys()) == {
        "naive_24h_persistence",
        "ridge_regression",
        "lightgbm_regressor",
    }
    assert saved_metrics["best_model"] == metrics["best_model"]

    # Confirm saved artifact bundle reloads cleanly and runs genuine 24h recursive forecasting
    bundle = joblib.load(model_path)
    assert bundle["feature_columns"] == FEATURE_COLUMNS
    sample_history = df["load_mw"].iloc[:MIN_HISTORY_HOURS].to_list()
    sample_last_ts = df["timestamp"].iloc[MIN_HISTORY_HOURS - 1]
    preds_24h = recursive_forecast(bundle["model"], sample_history, sample_last_ts, horizon=24)
    assert len(preds_24h) == 24
    assert (preds_24h["predicted_load_mw"] > 0).all()
