"""Turn the raw hourly series into model inputs.

Two rules keep the backtest honest:
1. Forecasts are made **day-ahead**: at midnight we predict all 24 hours of
   the next day. So the most recent demand a model may use is from 24 hours
   earlier ("lag 24"). Anything shorter would leak information we would not
   have in real life.
2. Temperature is the actual recorded temperature, standing in for a
   weather forecast. Real weather forecasts have errors, so real-world
   accuracy would be somewhat worse. This is stated in the README.
"""

import numpy as np
import pandas as pd

# Electricity demand is U-shaped in temperature: heating on cold days,
# air conditioning on hot days. "Degree" variables capture each side.
HEATING_BASE_C = 18.0
COOLING_BASE_C = 22.0


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hour": index.hour,
            "dayofweek": index.dayofweek,
            "month": index.month,
            "is_weekend": (index.dayofweek >= 5).astype(int),
        },
        index=index,
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """All features used by the models, plus the target column 'demand'."""
    out = calendar_features(df.index)
    out["holiday"] = df["holiday"].astype(int)
    out["temperature_c"] = df["temperature_c"]
    out["heating_degrees"] = np.maximum(HEATING_BASE_C - df["temperature_c"], 0)
    out["cooling_degrees"] = np.maximum(df["temperature_c"] - COOLING_BASE_C, 0)
    # Hot spells build up: buildings heat up over several hot days.
    out["temp_max_prev_24h"] = df["temperature_c"].shift(1).rolling(24).max()
    # Demand at the same hour yesterday and one week ago (both known day-ahead).
    out["lag_24"] = df["demand"].shift(24)
    out["lag_168"] = df["demand"].shift(168)
    out["demand"] = df["demand"]
    return out.dropna()


def one_hot_calendar(features: pd.DataFrame) -> pd.DataFrame:
    """Dummy variables for the linear model (hour-of-day x weekend, month)."""
    hour_type = features["hour"].astype(str) + np.where(features["is_weekend"] == 1, "_we", "_wd")
    dummies = pd.get_dummies(
        pd.DataFrame({"hour_type": hour_type, "month": features["month"].astype(str)}, index=features.index),
        drop_first=True,
        dtype=float,
    )
    return dummies
