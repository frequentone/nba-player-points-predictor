import numpy as np
import pandas as pd

from nba_props.quantile_model import pinball_loss, predict_quantiles, train_quantile_model


def _toy_xy(n=60, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.normal(size=n)})
    y = X["x"] * 5 + rng.normal(scale=2, size=n) + 20
    return X, y


def test_quantiles_are_ordered_low_to_high():
    X, y = _toy_xy()
    model = train_quantile_model(X, y)
    preds = predict_quantiles(model, X)
    assert (preds["p10"] <= preds["p50"]).all()
    assert (preds["p50"] <= preds["p90"]).all()


def test_pinball_loss_is_zero_for_perfect_predictions():
    y_true = [10, 20, 30]
    assert pinball_loss(y_true, y_true, quantile=0.5) == 0.0


def test_pinball_loss_penalizes_underprediction_more_at_high_quantile():
    y_true = [10.0]
    under_prediction = [5.0]
    over_prediction = [15.0]
    # At the 90th percentile, missing low should cost more than missing high.
    assert pinball_loss(y_true, under_prediction, 0.9) > pinball_loss(y_true, over_prediction, 0.9)
