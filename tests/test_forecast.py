import numpy as np
import pandas as pd
import pytest

from forecast import backtest, build_features, load_hourly
from forecast.evaluate import mape, peak_day_error, train_test_split_by_date
from forecast.features import COOLING_BASE_C, HEATING_BASE_C


@pytest.fixture(scope="module")
def raw():
    return load_hourly()


@pytest.fixture(scope="module")
def features(raw):
    return build_features(raw)


def test_data_is_complete_hourly(raw):
    assert len(raw) == 26_304                 # 3 years x 8,760 hours + 24 (2012 leap day)
    assert raw.index.is_monotonic_increasing
    assert raw["demand"].gt(0).all()


def test_lags_only_use_past_data(raw, features):
    # lag_24 at time t must equal demand exactly 24 hours earlier (no leakage).
    t = features.index[500]
    assert features.loc[t, "lag_24"] == pytest.approx(raw["demand"].shift(24).loc[t])
    assert features.loc[t, "lag_168"] == pytest.approx(raw["demand"].shift(168).loc[t])


def test_degree_variables(features):
    cold = features[features["temperature_c"] < HEATING_BASE_C]
    hot = features[features["temperature_c"] > COOLING_BASE_C]
    assert (cold["heating_degrees"] > 0).all() and (cold["cooling_degrees"] == 0).all()
    assert (hot["cooling_degrees"] > 0).all() and (hot["heating_degrees"] == 0).all()


def test_split_has_no_overlap(features):
    train, test = train_test_split_by_date(features, "2014-01-01")
    assert train.index.max() < test.index.min()
    assert test.index.min().year == 2014


def test_metrics():
    a = np.array([100.0, 200.0])
    assert mape(a, a) == 0
    assert mape(a, np.array([110.0, 180.0])) == pytest.approx(10.0)
    idx = pd.date_range("2014-01-01", periods=48, freq="h")
    actual = pd.Series(np.r_[np.full(24, 100.0), np.full(24, 200.0)], index=idx)
    assert peak_day_error(actual, actual.to_numpy() * 1.1) == pytest.approx(10.0)


def test_models_beat_naive_benchmark(features):
    scores, preds = backtest(features)
    naive, linear, gbm = scores["MAPE %"]
    assert linear < naive
    assert gbm < linear
    assert len(preds) == len(features[features.index.year == 2014])
