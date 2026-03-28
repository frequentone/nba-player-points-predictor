"""Quantile regression for genuine prediction intervals.

nba_props.model.prediction_interval just adds/subtracts the model's average
MAE around a point estimate -- a rough, constant-width band that doesn't
account for the fact that some games are inherently more predictable than
others (a steady 15-point role player vs. a boom-or-bust scorer). This module
trains XGBoost directly on the pinball loss for the 10th/50th/90th
percentiles, so the interval width itself is learned per-prediction from
rolling_std_pts and the other features, not just bolted on afterward.
"""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

DEFAULT_QUANTILES = (0.1, 0.5, 0.9)


def train_quantile_model(X_train, y_train, quantiles=DEFAULT_QUANTILES, random_state: int = 42) -> XGBRegressor:
    model = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=list(quantiles),
        multi_strategy="multi_output_tree",
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model


def predict_quantiles(model: XGBRegressor, X, quantiles=DEFAULT_QUANTILES) -> pd.DataFrame:
    preds = model.predict(X)
    preds = np.atleast_2d(preds)
    # Quantile crossing (e.g. p10 predicted above p50) is rare but possible
    # with tree-based quantile regression -- sorting per row keeps the
    # interval sane without discarding the raw estimates.
    preds = np.sort(preds, axis=1)
    columns = [f"p{int(q * 100)}" for q in quantiles]
    return pd.DataFrame(preds, columns=columns, index=X.index if hasattr(X, "index") else None)


def pinball_loss(y_true, y_pred, quantile: float) -> float:
    """Average pinball (quantile) loss -- the metric quantile regression actually optimizes."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))
