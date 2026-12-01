"""Model training, chronological comparison, and recursive 24-hour evaluation for VoltPredict.

Trains and compares three forecasting models on real historical hourly grid load:
1. Naive 24-hour persistence baseline
2. Ridge Regression (with training-only StandardScaler inside a Pipeline)
3. LightGBM Regressor

Selects the winning model strictly on Validation RMSE, evaluates it on completely
untouched Test data (both 1-step-ahead and genuine recursive 24-hour rollouts),
and saves:
- ``artifacts/model.joblib``
- ``artifacts/metrics.json``
- ``artifacts/forecast_vs_actual.png``
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Use non-interactive backend so chart generation works in terminals, Docker, and CI
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from src.features import (
    FEATURE_COLUMNS,
    MIN_HISTORY_HOURS,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    NaivePersistence24hRegressor,
    create_features,
    recursive_forecast,
)

LOGGER = logging.getLogger("voltpredict.train")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "grid_load_clean.csv"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def compute_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Compute MAE (MW), RMSE (MW), and MAPE (%) for load predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    if len(y_true_arr) == 0 or len(y_true_arr) != len(y_pred_arr):
        raise ValueError("y_true and y_pred must be non-empty arrays of identical length.")
    if (y_true_arr <= 0).any():
        raise ValueError("y_true must contain strictly positive values to compute MAPE.")

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(root_mean_squared_error(y_true_arr, y_pred_arr))
    mape = float(np.mean(np.abs((y_true_arr - y_pred_arr) / y_true_arr)) * 100.0)

    return {
        "mae_mw": round(mae, 3),
        "rmse_mw": round(rmse, 3),
        "mape_pct": round(mape, 4),
    }


def chronological_split(
    feature_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split time-series data chronologically into train, validation, and test sets.

    Never shuffles rows. Verifies strict temporal ordering across split boundaries.
    """
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.0.")

    df = feature_df.sort_values(TIMESTAMP_COLUMN, kind="mergesort").reset_index(drop=True)
    n_total = len(df)
    if n_total < 100:
        raise ValueError(f"Need at least 100 feature rows to split cleanly; got {n_total}.")

    train_end = int(n_total * train_ratio)
    val_end = int(n_total * (train_ratio + val_ratio))

    train_df = df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = df.iloc[val_end:].copy().reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more chronological splits ended up empty.")

    # Strict temporal ordering verification
    if not (
        train_df[TIMESTAMP_COLUMN].iloc[-1]
        < val_df[TIMESTAMP_COLUMN].iloc[0]
        <= val_df[TIMESTAMP_COLUMN].iloc[-1]
        < test_df[TIMESTAMP_COLUMN].iloc[0]
    ):
        raise ValueError("Chronological ordering check failed across train/val/test splits.")

    return train_df, val_df, test_df


def build_models(random_state: int = 42) -> dict[str, Any]:
    """Construct the three candidate models for comparison."""
    return {
        "naive_24h_persistence": NaivePersistence24hRegressor(lag_column="lag_24h"),
        "ridge_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=1.0)),
            ]
        ),
        "lightgbm_regressor": lgb.LGBMRegressor(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.9,
            subsample_freq=1,
            colsample_bytree=0.9,
            min_child_samples=20,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def evaluate_recursive_24h_on_test(
    model: Any,
    full_clean_df: pd.DataFrame,
    test_start_timestamp: pd.Timestamp,
    horizon: int = 24,
    num_windows: int = 30,
) -> tuple[dict[str, Any], list[pd.DataFrame]]:
    """Evaluate genuine recursive 24-hour forecasting across multiple untouched test origins.

    Selects up to ``num_windows`` evenly spaced forecast origins inside the
    untouched test set, feeds ONLY past real observations up to each origin,
    generates a genuine recursive 24-hour forecast, and compares predictions
    against untouched future test actuals.
    """
    df = full_clean_df.copy()
    df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN], utc=True)
    df = df.sort_values(TIMESTAMP_COLUMN, kind="mergesort").reset_index(drop=True)

    test_start_idx = int(df.index[df[TIMESTAMP_COLUMN] == test_start_timestamp][0])
    # Origin index T means we use actuals up to index T (inclusive), and predict T+1 .. T+horizon.
    # For T+1 to lie inside the untouched test set, earliest valid origin is test_start_idx - 1.
    earliest_origin = max(MIN_HISTORY_HOURS - 1, test_start_idx - 1)
    latest_origin = len(df) - 1 - horizon

    if latest_origin < earliest_origin:
        raise ValueError("Test set is too short to run recursive 24-hour evaluation.")

    # Candidate non-overlapping daily origins spaced by at least `horizon` hours
    candidate_origins = list(range(earliest_origin, latest_origin + 1, horizon))
    if len(candidate_origins) > num_windows:
        picked_positions = np.linspace(0, len(candidate_origins) - 1, num_windows, dtype=int)
        origins = [candidate_origins[int(i)] for i in picked_positions]
    else:
        origins = candidate_origins

    all_actuals: list[float] = []
    all_preds: list[float] = []
    horizon_errors: dict[int, list[tuple[float, float]]] = {h: [] for h in range(1, horizon + 1)}
    window_frames: list[pd.DataFrame] = []

    loads = df[TARGET_COLUMN].to_numpy(dtype=float)
    timestamps = df[TIMESTAMP_COLUMN]

    for origin_idx in origins:
        history_slice = loads[origin_idx - MIN_HISTORY_HOURS + 1 : origin_idx + 1]
        origin_ts = timestamps.iloc[origin_idx]

        forecast_df = recursive_forecast(
            model=model,
            history_loads=history_slice,
            last_timestamp=origin_ts,
            horizon=horizon,
        )

        actual_slice = loads[origin_idx + 1 : origin_idx + 1 + horizon]
        pred_slice = forecast_df["predicted_load_mw"].to_numpy(dtype=float)

        all_actuals.extend(actual_slice.tolist())
        all_preds.extend(pred_slice.tolist())

        for h in range(1, horizon + 1):
            horizon_errors[h].append((float(actual_slice[h - 1]), float(pred_slice[h - 1])))

        window_df = forecast_df.copy()
        window_df["actual_load_mw"] = actual_slice
        window_frames.append(window_df)

    overall_metrics = compute_metrics(np.array(all_actuals), np.array(all_preds))

    horizon_breakdown: dict[str, dict[str, float]] = {}
    for h in [1, 6, 12, 18, 24]:
        if h <= horizon:
            y_t = np.array([pair[0] for pair in horizon_errors[h]])
            y_p = np.array([pair[1] for pair in horizon_errors[h]])
            horizon_breakdown[f"hour_+{h}h"] = compute_metrics(y_t, y_p)

    summary = {
        "windows_evaluated": len(origins),
        "total_forecast_hours": len(all_actuals),
        **overall_metrics,
        "by_horizon": horizon_breakdown,
    }
    return summary, window_frames


def generate_forecast_plot(
    full_clean_df: pd.DataFrame,
    best_model: Any,
    best_model_name: str,
    naive_model: Any,
    test_start_timestamp: pd.Timestamp,
    output_path: Path,
) -> Path:
    """Create a publication-quality plot comparing actuals vs. genuine 24h recursive forecasts.

    Top panel: 7 consecutive untouched test days (7 back-to-back 24-hour recursive
    forecasts vs. actual load and the naive 24-hour baseline).
    Bottom panel: Detailed zoom-in on a single 24-hour recursive forecast window.
    """
    df = full_clean_df.copy()
    df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN], utc=True)
    df = df.sort_values(TIMESTAMP_COLUMN, kind="mergesort").reset_index(drop=True)

    test_start_idx = int(df.index[df[TIMESTAMP_COLUMN] == test_start_timestamp][0])
    test_len = len(df) - test_start_idx

    # Pick a clean 7-day (168h) segment inside the untouched test set (or as many full days as fit)
    num_days = min(7, max(1, test_len // 24))
    # Start near the middle of the test set when possible so it's representative
    mid_offset = max(0, ((test_len // 2) - (num_days * 12)) // 24 * 24)
    start_idx = max(MIN_HISTORY_HOURS, test_start_idx + mid_offset)
    if start_idx + num_days * 24 > len(df):
        start_idx = max(MIN_HISTORY_HOURS, len(df) - num_days * 24)

    loads = df[TARGET_COLUMN].to_numpy(dtype=float)
    timestamps = df[TIMESTAMP_COLUMN]

    best_frames: list[pd.DataFrame] = []
    naive_frames: list[pd.DataFrame] = []

    for day in range(num_days):
        origin_idx = start_idx + day * 24 - 1
        history_slice = loads[origin_idx - MIN_HISTORY_HOURS + 1 : origin_idx + 1]
        origin_ts = timestamps.iloc[origin_idx]

        best_day = recursive_forecast(best_model, history_slice, origin_ts, horizon=24)
        naive_day = recursive_forecast(naive_model, history_slice, origin_ts, horizon=24)
        actual_day = loads[origin_idx + 1 : origin_idx + 25]

        best_day["actual_load_mw"] = actual_day
        best_day["naive_load_mw"] = naive_day["predicted_load_mw"].to_numpy(dtype=float)
        best_frames.append(best_day)
        naive_frames.append(naive_day)

    week_df = pd.concat(best_frames, ignore_index=True)
    week_metrics = compute_metrics(week_df["actual_load_mw"], week_df["predicted_load_mw"])

    # Pick the middle day for the 24-hour zoom-in panel
    focus_day_df = best_frames[len(best_frames) // 2]
    day_metrics = compute_metrics(focus_day_df["actual_load_mw"], focus_day_df["predicted_load_mw"])

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5), dpi=150)

    # Panel 1: Multi-day untouched test window (daily recursive 24h rollouts)
    ax1 = axes[0]
    ax1.plot(
        week_df["timestamp"],
        week_df["actual_load_mw"],
        label="Actual Grid Load (MW)",
        color="#0f172a",
        linewidth=2.0,
    )
    ax1.plot(
        week_df["timestamp"],
        week_df["predicted_load_mw"],
        label=f"{best_model_name} (24h Recursive)",
        color="#0284c7",
        linewidth=1.9,
        linestyle="-",
    )
    ax1.plot(
        week_df["timestamp"],
        week_df["naive_load_mw"],
        label="Naive 24h Persistence Baseline",
        color="#94a3b8",
        linewidth=1.4,
        linestyle="--",
    )
    ax1.set_title(
        f"VoltPredict Untouched Test Set — {num_days}-Day Daily 24h Recursive Forecasts "
        f"(MAE: {week_metrics['mae_mw']:,.1f} MW | RMSE: {week_metrics['rmse_mw']:,.1f} MW | "
        f"MAPE: {week_metrics['mape_pct']:.2f}%)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax1.set_ylabel("Electricity Load (MW)")
    ax1.margins(y=0.16)
    ax1.grid(True, linestyle=":", alpha=0.55)
    ax1.legend(loc="upper right", frameon=True)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

    # Panel 2: Single 24-hour recursive forecast zoom-in
    ax2 = axes[1]
    hours_ahead = np.arange(1, len(focus_day_df) + 1)
    ax2.plot(
        hours_ahead,
        focus_day_df["actual_load_mw"],
        marker="o",
        markersize=4.5,
        label="Actual Grid Load (MW)",
        color="#0f172a",
        linewidth=2.0,
    )
    ax2.plot(
        hours_ahead,
        focus_day_df["predicted_load_mw"],
        marker="s",
        markersize=4.2,
        label=f"{best_model_name} (Recursive Forecast)",
        color="#0284c7",
        linewidth=2.0,
    )
    ax2.plot(
        hours_ahead,
        focus_day_df["naive_load_mw"],
        marker="^",
        markersize=4.0,
        label="Naive 24h Persistence Baseline",
        color="#94a3b8",
        linewidth=1.5,
        linestyle="--",
    )
    focus_date = pd.Timestamp(focus_day_df["timestamp"].iloc[0]).strftime("%Y-%m-%d")
    ax2.set_title(
        f"Single 24-Hour Recursive Forecast Zoom-In (Start: {focus_date} UTC) — "
        f"MAE: {day_metrics['mae_mw']:,.1f} MW | RMSE: {day_metrics['rmse_mw']:,.1f} MW | "
        f"MAPE: {day_metrics['mape_pct']:.2f}%",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Forecast Horizon (Hours Ahead)")
    ax2.set_ylabel("Electricity Load (MW)")
    ax2.margins(y=0.14)
    ax2.set_xticks(range(1, 25))
    ax2.grid(True, linestyle=":", alpha=0.55)
    ax2.legend(loc="upper right", frameon=True)

    plt.tight_layout(pad=2.0)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved forecast vs. actual chart to %s.", output_path)
    return output_path


def run_training(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    recursive_eval_windows: int = 30,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute the full Phase 2 ML training, model comparison, and evaluation pipeline."""
    data_path = Path(data_path)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {data_path}. Run Phase 1 ingestion first (`python -m src.ingest`)."
        )

    LOGGER.info("Loading cleaned hourly grid load data from %s ...", data_path)
    clean_df = pd.read_csv(data_path)

    LOGGER.info("Engineering leakage-free lag, rolling, and cyclical calendar features ...")
    feature_df = create_features(clean_df, drop_na=True)

    LOGGER.info(
        "Splitting %d supervised rows chronologically (%.0f%% train / %.0f%% val / %.0f%% test) ...",
        len(feature_df),
        train_ratio * 100,
        val_ratio * 100,
        (1.0 - train_ratio - val_ratio) * 100,
    )
    train_df, val_df, test_df = chronological_split(
        feature_df, train_ratio=train_ratio, val_ratio=val_ratio
    )

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN]
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df[TARGET_COLUMN]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN]

    candidates = build_models(random_state=random_state)
    fitted_models: dict[str, Any] = {}
    validation_results: dict[str, dict[str, Any]] = {}
    training_times_sec: dict[str, float] = {}

    for model_name, model in candidates.items():
        LOGGER.info("Training model: %s ...", model_name)
        t0 = time.perf_counter()

        if isinstance(model, lgb.LGBMRegressor):
            model.fit(
                X_train,
                y_train,
                eval_X=X_val,
                eval_y=y_val,
                callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            )
        else:
            model.fit(X_train, y_train)

        elapsed = round(time.perf_counter() - t0, 3)
        training_times_sec[model_name] = elapsed
        fitted_models[model_name] = model

        val_preds = model.predict(X_val)
        val_metrics = compute_metrics(y_val, val_preds)
        validation_results[model_name] = {
            **val_metrics,
            "train_time_sec": elapsed,
        }
        if isinstance(model, lgb.LGBMRegressor) and model.best_iteration_ is not None:
            validation_results[model_name]["best_iteration"] = int(model.best_iteration_)

        LOGGER.info(
            "  [VAL] %-22s | MAE: %8.2f MW | RMSE: %8.2f MW | MAPE: %6.3f%% | Time: %.3fs",
            model_name,
            val_metrics["mae_mw"],
            val_metrics["rmse_mw"],
            val_metrics["mape_pct"],
            elapsed,
        )

    # Choose the best model strictly based on Validation RMSE (untouched test is NOT used for selection)
    best_model_name = min(
        validation_results.keys(),
        key=lambda name: validation_results[name]["rmse_mw"],
    )
    best_model = fitted_models[best_model_name]
    LOGGER.info(
        "Selected best model based on lowest Validation RMSE: %s (%.2f MW).",
        best_model_name,
        validation_results[best_model_name]["rmse_mw"],
    )

    # Evaluate on completely untouched test data (both 1-step-ahead and genuine recursive 24-hour)
    test_start_ts = pd.Timestamp(test_df[TIMESTAMP_COLUMN].iloc[0])
    test_1step_results: dict[str, dict[str, float]] = {}
    test_recursive_24h_results: dict[str, dict[str, Any]] = {}

    for model_name, model in fitted_models.items():
        test_preds = model.predict(X_test)
        test_1step_results[model_name] = compute_metrics(y_test, test_preds)

        rec_summary, _ = evaluate_recursive_24h_on_test(
            model=model,
            full_clean_df=clean_df,
            test_start_timestamp=test_start_ts,
            horizon=24,
            num_windows=recursive_eval_windows,
        )
        test_recursive_24h_results[model_name] = rec_summary

        LOGGER.info(
            "  [TEST 1-step] %-22s | MAE: %8.2f MW | RMSE: %8.2f MW | MAPE: %6.3f%%",
            model_name,
            test_1step_results[model_name]["mae_mw"],
            test_1step_results[model_name]["rmse_mw"],
            test_1step_results[model_name]["mape_pct"],
        )
        LOGGER.info(
            "  [TEST 24h-rec] %-21s | MAE: %8.2f MW | RMSE: %8.2f MW | MAPE: %6.3f%% (%d windows)",
            model_name,
            rec_summary["mae_mw"],
            rec_summary["rmse_mw"],
            rec_summary["mape_pct"],
            rec_summary["windows_evaluated"],
        )

    # Historical load statistics computed strictly on the training split (for Phase 3 risk thresholds)
    train_loads = train_df[TARGET_COLUMN].to_numpy(dtype=float)
    train_load_stats = {
        "min_mw": round(float(np.min(train_loads)), 2),
        "mean_mw": round(float(np.mean(train_loads)), 2),
        "p50_mw": round(float(np.percentile(train_loads, 50)), 2),
        "p75_mw": round(float(np.percentile(train_loads, 75)), 2),
        "p90_mw": round(float(np.percentile(train_loads, 90)), 2),
        "p95_mw": round(float(np.percentile(train_loads, 95)), 2),
        "max_mw": round(float(np.max(train_loads)), 2),
    }

    trained_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Save trained model artifact bundle
    model_path = artifacts_dir / "model.joblib"
    model_bundle = {
        "model": best_model,
        "model_name": best_model_name,
        "feature_columns": FEATURE_COLUMNS,
        "min_history_hours": MIN_HISTORY_HOURS,
        "target_column": TARGET_COLUMN,
        "trained_at_utc": trained_at_utc,
        "train_load_stats": train_load_stats,
    }
    joblib.dump(model_bundle, model_path)
    LOGGER.info("Saved best model artifact bundle to %s.", model_path)

    # Save structured metrics JSON
    metrics_payload: dict[str, Any] = {
        "trained_at_utc": trained_at_utc,
        "dataset_path": str(data_path),
        "feature_columns": FEATURE_COLUMNS,
        "min_history_hours": MIN_HISTORY_HOURS,
        "split_strategy": "chronological_no_shuffle",
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "start_utc": pd.Timestamp(train_df[TIMESTAMP_COLUMN].iloc[0]).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end_utc": pd.Timestamp(train_df[TIMESTAMP_COLUMN].iloc[-1]).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "validation": {
                "rows": int(len(val_df)),
                "start_utc": pd.Timestamp(val_df[TIMESTAMP_COLUMN].iloc[0]).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end_utc": pd.Timestamp(val_df[TIMESTAMP_COLUMN].iloc[-1]).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
            "test": {
                "rows": int(len(test_df)),
                "start_utc": pd.Timestamp(test_df[TIMESTAMP_COLUMN].iloc[0]).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end_utc": pd.Timestamp(test_df[TIMESTAMP_COLUMN].iloc[-1]).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        },
        "selection_metric": "validation_rmse_mw",
        "best_model": best_model_name,
        "validation_metrics": validation_results,
        "test_1step_metrics": test_1step_results,
        "test_recursive_24h_metrics": test_recursive_24h_results,
        "best_model_test_summary": {
            "model_name": best_model_name,
            "one_step_ahead": test_1step_results[best_model_name],
            "recursive_24h": test_recursive_24h_results[best_model_name],
        },
        "train_load_stats": train_load_stats,
    }

    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    LOGGER.info("Saved evaluation metrics to %s.", metrics_path)

    # Save forecast vs. actual chart
    plot_path = artifacts_dir / "forecast_vs_actual.png"
    generate_forecast_plot(
        full_clean_df=clean_df,
        best_model=best_model,
        best_model_name=best_model_name,
        naive_model=fitted_models["naive_24h_persistence"],
        test_start_timestamp=test_start_ts,
        output_path=plot_path,
    )

    return metrics_payload


def format_training_summary(metrics: dict[str, Any]) -> str:
    """Render a clean human-readable model comparison summary for the terminal."""
    lines = [
        "=" * 76,
        "VOLTPREDICT - PHASE 2 ML TRAINING & MODEL COMPARISON REPORT",
        "=" * 76,
        f"Best Model (Selected on Validation RMSE): {metrics['best_model']}",
        f"Split Strategy                          : {metrics['split_strategy']}",
        f"  Train      : {metrics['splits']['train']['rows']:,} rows "
        f"({metrics['splits']['train']['start_utc']} -> {metrics['splits']['train']['end_utc']})",
        f"  Validation : {metrics['splits']['validation']['rows']:,} rows "
        f"({metrics['splits']['validation']['start_utc']} -> {metrics['splits']['validation']['end_utc']})",
        f"  Test       : {metrics['splits']['test']['rows']:,} rows "
        f"({metrics['splits']['test']['start_utc']} -> {metrics['splits']['test']['end_utc']})",
        "-" * 76,
        "VALIDATION SET COMPARISON (1-Step Ahead)",
        f"  {'Model':<24} {'MAE (MW)':>10} {'RMSE (MW)':>11} {'MAPE (%)':>10}",
    ]
    for name, m in metrics["validation_metrics"].items():
        marker = " *" if name == metrics["best_model"] else ""
        lines.append(
            f"  {name + marker:<24} {m['mae_mw']:>10,.2f} {m['rmse_mw']:>11,.2f} {m['mape_pct']:>9.3f}%"
        )

    lines.extend(
        [
            "-" * 76,
            "UNTOUCHED TEST SET (1-Step Ahead)",
            f"  {'Model':<24} {'MAE (MW)':>10} {'RMSE (MW)':>11} {'MAPE (%)':>10}",
        ]
    )
    for name, m in metrics["test_1step_metrics"].items():
        marker = " *" if name == metrics["best_model"] else ""
        lines.append(
            f"  {name + marker:<24} {m['mae_mw']:>10,.2f} {m['rmse_mw']:>11,.2f} {m['mape_pct']:>9.3f}%"
        )

    lines.extend(
        [
            "-" * 76,
            "UNTOUCHED TEST SET (Genuine Recursive 24-Hour Forecasts)",
            f"  {'Model':<24} {'MAE (MW)':>10} {'RMSE (MW)':>11} {'MAPE (%)':>10} {'Windows':>9}",
        ]
    )
    for name, m in metrics["test_recursive_24h_metrics"].items():
        marker = " *" if name == metrics["best_model"] else ""
        lines.append(
            f"  {name + marker:<24} {m['mae_mw']:>10,.2f} {m['rmse_mw']:>11,.2f} "
            f"{m['mape_pct']:>9.3f}% {m['windows_evaluated']:>9}"
        )

    lines.append("=" * 76)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Phase 2 training."""
    parser = argparse.ArgumentParser(description="VoltPredict ML training and evaluation pipeline.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to cleaned hourly CSV generated by src/ingest.py.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory where model.joblib, metrics.json, and forecast_vs_actual.png are saved.",
    )
    parser.add_argument(
        "--recursive-eval-windows",
        type=int,
        default=30,
        help="Number of non-overlapping 24-hour test windows for recursive evaluation.",
    )
    return parser


def main() -> None:
    """CLI entry point for Phase 2 ML training."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = build_arg_parser().parse_args()
    metrics = run_training(
        data_path=args.data_path,
        artifacts_dir=args.artifacts_dir,
        recursive_eval_windows=args.recursive_eval_windows,
    )
    print(format_training_summary(metrics))


if __name__ == "__main__":
    main()
