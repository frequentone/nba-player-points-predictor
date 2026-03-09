"""Baseline models and the XGBoost regressor used for the real predictions."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

from nba_props.config import BEST_XGB_PARAMS


def rolling_avg_baseline_mae(test_df: pd.DataFrame, target_col: str = "PTS") -> float:
    """MAE of predicting next game's points as rolling_avg_pts_5.

    This is the floor: it uses no model at all, just the 5-game rolling
    average that's already a feature. Anything that can't beat this isn't
    worth deploying.
    """
    return mean_absolute_error(test_df[target_col], test_df["rolling_avg_pts_5"])


def train_linear_regression(X_train, y_train) -> LinearRegression:
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_xgb_model(X_train, y_train, params: dict | None = None) -> XGBRegressor:
    model = XGBRegressor(**(params or BEST_XGB_PARAMS))
    model.fit(X_train, y_train)
    return model


def evaluate_mae(model, X_test, y_test) -> float:
    preds = model.predict(X_test)
    return mean_absolute_error(y_test, preds)


def prediction_interval(point_estimate: float, mae: float) -> tuple[float, float]:
    """A simple +/- MAE band around a point prediction.

    Not a true confidence interval (that would need the residual
    distribution, which isn't normal for a bounded stat like points) -- just
    a quick, honest way to communicate "off by roughly this much on average"
    alongside the point estimate.
    """
    return max(0.0, point_estimate - mae), point_estimate + mae
