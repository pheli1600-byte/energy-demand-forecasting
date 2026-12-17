"""Backtesting: train on the past, score on a period the model never saw."""

import numpy as np
import pandas as pd

from .models import ALL_MODELS


def mae(actual, pred) -> float:
    return float(np.mean(np.abs(actual - pred)))


def mape(actual, pred) -> float:
    return float(100 * np.mean(np.abs(actual - pred) / actual))


def peak_day_error(actual: pd.Series, pred: np.ndarray) -> float:
    """Average % error on each day's highest-demand hour.

    Grid operators care most about peaks: that's when blackouts happen and
    when electricity is most expensive.
    """
    frame = pd.DataFrame({"actual": actual, "pred": pred}, index=actual.index)
    daily = frame.groupby(frame.index.date).agg(actual_peak=("actual", "max"), pred_peak=("pred", "max"))
    return mape(daily["actual_peak"], daily["pred_peak"])


def train_test_split_by_date(features: pd.DataFrame, test_start: str):
    tz = features.index.tz
    cut = pd.Timestamp(test_start, tz=tz)
    return features[features.index < cut], features[features.index >= cut]


def backtest(features: pd.DataFrame, test_start: str = "2014-01-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit every model on data before test_start; score on data after.

    Returns (scores table, predictions frame).
    """
    train, test = train_test_split_by_date(features, test_start)
    preds = pd.DataFrame({"actual": test["demand"]}, index=test.index)
    rows = []
    for model_cls in ALL_MODELS:
        model = model_cls().fit(train)
        p = model.predict(test)
        preds[model.name] = p
        rows.append({
            "model": model.name,
            "MAE": mae(test["demand"].to_numpy(), p),
            "MAPE %": mape(test["demand"].to_numpy(), p),
            "Daily peak error %": peak_day_error(test["demand"], p),
        })
    scores = pd.DataFrame(rows)
    base = scores.loc[0, "MAPE %"]
    scores["Improvement vs naive %"] = 100 * (1 - scores["MAPE %"] / base)
    return scores, preds


def error_by_temperature(preds: pd.DataFrame, temperature: pd.Series, model_name: str) -> pd.DataFrame:
    """Where does the model struggle? Usually on the hottest days."""
    bins = [-np.inf, 10, 15, 20, 25, 30, 35, np.inf]
    labels = ["<10°C", "10-15", "15-20", "20-25", "25-30", "30-35", "35°C+"]
    t = temperature.reindex(preds.index)
    ape = 100 * (preds[model_name] - preds["actual"]).abs() / preds["actual"]
    out = pd.DataFrame({"band": pd.cut(t, bins=bins, labels=labels), "ape": ape})
    return out.groupby("band", observed=True)["ape"].agg(["mean", "count"]).rename(
        columns={"mean": "MAPE %", "count": "hours"})
