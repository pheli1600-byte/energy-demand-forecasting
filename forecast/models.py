"""Three forecasting models, from simplest to most flexible.

Every model has the same interface: fit(train_features) then
predict(test_features) -> numpy array of demand forecasts.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from .features import one_hot_calendar


class SeasonalNaive:
    """Benchmark: demand will be the same as this hour one week ago.

    Any model worth using has to beat this.
    """

    name = "Seasonal naive (same hour last week)"

    def fit(self, train: pd.DataFrame) -> "SeasonalNaive":
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return test["lag_168"].to_numpy()


class TemperatureRegression:
    """Linear regression on calendar dummies + heating/cooling degrees.

    Easy to interpret: each coefficient says how much demand changes per
    degree of heating or cooling, holding the time of day fixed.
    """

    name = "Linear regression (calendar + temperature)"

    def _design(self, df: pd.DataFrame) -> pd.DataFrame:
        x = one_hot_calendar(df)
        x["holiday"] = df["holiday"]
        x["heating_degrees"] = df["heating_degrees"]
        x["cooling_degrees"] = df["cooling_degrees"]
        x["cooling_degrees_sq"] = df["cooling_degrees"] ** 2
        x["temp_max_prev_24h"] = df["temp_max_prev_24h"]
        x["lag_24"] = df["lag_24"]
        return x

    def fit(self, train: pd.DataFrame) -> "TemperatureRegression":
        x = self._design(train)
        self.columns_ = x.columns
        self.model_ = LinearRegression().fit(x, train["demand"])
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        x = self._design(test).reindex(columns=self.columns_, fill_value=0.0)
        return self.model_.predict(x)

    def coefficients(self) -> pd.Series:
        return pd.Series(self.model_.coef_, index=self.columns_)


class GradientBoosting:
    """Gradient-boosted trees: learns non-linear effects and interactions
    (e.g. heat matters more on weekday afternoons) without us specifying them.
    """

    name = "Gradient boosting (all features)"
    feature_cols = [
        "hour", "dayofweek", "month", "is_weekend", "holiday", "temperature_c",
        "temp_max_prev_24h", "lag_24", "lag_168",
    ]

    def __init__(self, random_state: int = 0):
        self.random_state = random_state

    def fit(self, train: pd.DataFrame) -> "GradientBoosting":
        self.model_ = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=self.random_state,
        ).fit(train[self.feature_cols], train["demand"])
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(test[self.feature_cols])


ALL_MODELS = [SeasonalNaive, TemperatureRegression, GradientBoosting]
