"""Leakage-free feature engineering and recursive 24-hour forecasting for VoltPredict.

Every feature computed for timestamp ``t`` strictly uses observations from
timestamps ``<= t - 1 hour`` plus known calendar information for ``t``.
Both offline batch training (``create_features``) and online single-step /
recursive inference (``build_single_step_features`` & ``recursive_forecast``)
share the exact same feature definitions to prevent training-serving skew.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

TARGET_COLUMN = "load_mw"
TIMESTAMP_COLUMN = "timestamp"
MIN_HISTORY_HOURS = 168

FEATURE_COLUMNS: list[str] = [
    "lag_1h",
    "lag_24h",
    "lag_168h",
    "rolling_mean_24h",
    "rolling_std_24h",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
]


class NaivePersistence24hRegressor:
    """Domain baseline that predicts demand equals the load exactly 24 hours earlier.

    Implements a scikit-learn-compatible ``fit`` / ``predict`` interface so it
    can be evaluated alongside Ridge Regression and LightGBM using the exact
    same batch and recursive 24-hour forecasting code.
    """

    def __init__(self, lag_column: str = "lag_24h") -> None:
        self.lag_column = lag_column
        self.is_fitted_: bool = False

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "NaivePersistence24hRegressor":
        """Validate input schema (no parameters to learn for persistence baseline)."""
        if self.lag_column not in X.columns:
            raise ValueError(f"Expected column '{self.lag_column}' in features DataFrame.")
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return the 24-hour lagged load as the prediction."""
        if not self.is_fitted_:
            raise RuntimeError("NaivePersistence24hRegressor must be fitted before predict().")
        if self.lag_column not in X.columns:
            raise ValueError(f"Expected column '{self.lag_column}' in features DataFrame.")
        return X[self.lag_column].to_numpy(dtype=float)


def _validate_hourly_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns, parse UTC timestamps, and confirm uniform 1-hour spacing."""
    required = {TIMESTAMP_COLUMN, TARGET_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {sorted(missing)}")

    out = df[[TIMESTAMP_COLUMN, TARGET_COLUMN]].copy()
    if out.empty:
        raise ValueError("Input DataFrame is empty.")

    out[TIMESTAMP_COLUMN] = pd.to_datetime(out[TIMESTAMP_COLUMN], utc=True, errors="coerce")
    if out[TIMESTAMP_COLUMN].isna().any():
        raise ValueError("Input DataFrame contains unparseable timestamps.")

    out[TARGET_COLUMN] = pd.to_numeric(out[TARGET_COLUMN], errors="coerce")
    if out[TARGET_COLUMN].isna().any() or not np.isfinite(out[TARGET_COLUMN].to_numpy()).all():
        raise ValueError("Input DataFrame contains missing or non-finite load_mw values.")

    if (out[TARGET_COLUMN] <= 0).any():
        raise ValueError("Input DataFrame contains non-positive load_mw values.")

    out = out.sort_values(TIMESTAMP_COLUMN, kind="mergesort").reset_index(drop=True)

    if out[TIMESTAMP_COLUMN].duplicated().any():
        raise ValueError("Input DataFrame contains duplicate timestamps.")

    diffs = out[TIMESTAMP_COLUMN].diff().dropna()
    if not (diffs == pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Input DataFrame timestamps must be uniformly spaced at exact 1-hour intervals "
            "before computing lag features."
        )

    return out


def create_features(df: pd.DataFrame, drop_na: bool = True) -> pd.DataFrame:
    """Create leakage-free lag, rolling, and calendar features from hourly grid load data.

    Parameters
    ----------
    df:
        Cleaned hourly DataFrame containing ``timestamp`` and ``load_mw``.
    drop_na:
        If True (default), drops the initial 168 warmup rows where lag or
        rolling features are undefined.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``timestamp``, ``load_mw``, and all columns in
        ``FEATURE_COLUMNS``.
    """
    data = _validate_hourly_dataframe(df)

    # Strictly causal shifted series: at time t, past_load[t] = load_mw[t - 1].
    # Computing rolling stats on past_load guarantees load_mw[t] NEVER leaks into features for t.
    past_load = data[TARGET_COLUMN].shift(1)

    data["lag_1h"] = past_load
    data["lag_24h"] = data[TARGET_COLUMN].shift(24)
    data["lag_168h"] = data[TARGET_COLUMN].shift(168)
    data["rolling_mean_24h"] = past_load.rolling(window=24, min_periods=24).mean()
    data["rolling_std_24h"] = past_load.rolling(window=24, min_periods=24).std(ddof=1)

    hour = data[TIMESTAMP_COLUMN].dt.hour.astype(float)
    angle = 2.0 * math.pi * hour / 24.0
    data["hour_sin"] = np.sin(angle)
    data["hour_cos"] = np.cos(angle)

    day_of_week = data[TIMESTAMP_COLUMN].dt.day_of_week.astype(int)
    data["day_of_week"] = day_of_week
    data["is_weekend"] = (day_of_week >= 5).astype(int)

    if drop_na:
        data = data.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)

    return data[[TIMESTAMP_COLUMN, TARGET_COLUMN, *FEATURE_COLUMNS]]


def build_single_step_features(
    history_loads: Sequence[float],
    target_timestamp: pd.Timestamp | str,
) -> dict[str, float | int]:
    """Build the 9 feature values for a single future timestamp from past hourly history.

    Parameters
    ----------
    history_loads:
        Chronologically ordered past hourly load readings (oldest -> most recent),
        containing at least ``MIN_HISTORY_HOURS`` (168) valid positive values.
        The last element ``history_loads[-1]`` corresponds to ``target_timestamp - 1h``.
    target_timestamp:
        The UTC timestamp being predicted.

    Returns
    -------
    dict[str, float | int]
        Dictionary keyed by ``FEATURE_COLUMNS``, matching ``create_features``
        to floating-point precision.
    """
    values = np.asarray(history_loads, dtype=float)
    if values.ndim != 1 or len(values) < MIN_HISTORY_HOURS:
        raise ValueError(
            f"At least {MIN_HISTORY_HOURS} consecutive hourly readings are required; "
            f"received {len(values)}."
        )
    if not np.isfinite(values).all():
        raise ValueError("history_loads must contain only finite numeric values.")
    if (values <= 0).any():
        raise ValueError("history_loads must contain strictly positive demand values.")

    ts = pd.Timestamp(target_timestamp)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")

    recent_24 = values[-24:]
    hour = float(ts.hour)
    angle = 2.0 * math.pi * hour / 24.0
    day_of_week = int(ts.day_of_week)
    is_weekend = 1 if day_of_week >= 5 else 0

    return {
        "lag_1h": float(values[-1]),
        "lag_24h": float(values[-24]),
        "lag_168h": float(values[-168]),
        "rolling_mean_24h": float(np.mean(recent_24)),
        "rolling_std_24h": float(np.std(recent_24, ddof=1)),
        "hour_sin": float(math.sin(angle)),
        "hour_cos": float(math.cos(angle)),
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
    }


def recursive_forecast(
    model: Any,
    history_loads: Sequence[float],
    last_timestamp: pd.Timestamp | str,
    horizon: int = 24,
) -> pd.DataFrame:
    """Generate a genuine multi-step recursive hourly forecast without future leakage.

    Starting from ``last_timestamp``, predicts hours ``+1`` through ``+horizon``
    one hour at a time. Each predicted value is appended to the rolling history
    buffer and fed back as input to compute ``lag_1h``, ``rolling_mean_24h``,
    ``rolling_std_24h`` (and further lags if ``horizon > 24``) for subsequent hours.

    Parameters
    ----------
    model:
        Trained estimator with a ``predict(X: pd.DataFrame)`` method.
    history_loads:
        At least 168 consecutive past hourly electricity readings ending at
        ``last_timestamp``.
    last_timestamp:
        UTC timestamp of the last known observation (``history_loads[-1]``).
    horizon:
        Number of future hours to predict (default: 24).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``['timestamp', 'predicted_load_mw']`` of length ``horizon``.
    """
    if horizon < 1:
        raise ValueError(f"Forecast horizon must be >= 1; received {horizon}.")

    buffer = [float(v) for v in history_loads]
    # Validate initial buffer using the single-step helper before entering loop
    last_ts = pd.Timestamp(last_timestamp)
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    else:
        last_ts = last_ts.tz_convert("UTC")

    forecast_rows: list[dict[str, Any]] = []

    for step in range(1, horizon + 1):
        target_ts = last_ts + pd.Timedelta(hours=step)
        feat_dict = build_single_step_features(buffer, target_ts)
        X_step = pd.DataFrame([feat_dict], columns=FEATURE_COLUMNS)

        pred = float(model.predict(X_step)[0])
        if not math.isfinite(pred):
            raise ValueError(f"Model produced non-finite prediction at step +{step}h.")
        # Physical guard: grid electricity load cannot be negative; clip to small epsilon if ever <= 0
        pred = max(pred, 1e-3)

        buffer.append(pred)
        forecast_rows.append(
            {
                "timestamp": target_ts,
                "predicted_load_mw": round(pred, 3),
            }
        )

    return pd.DataFrame(forecast_rows)
