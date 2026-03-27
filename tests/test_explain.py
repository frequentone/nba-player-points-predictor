import numpy as np
import pandas as pd

from nba_props.explain import explain_single_prediction, mean_abs_shap_by_feature


def test_mean_abs_shap_by_feature_sums_magnitude_not_signed_value():
    shap_values = np.array([[1.0, -5.0], [-1.0, 5.0]])
    result = mean_abs_shap_by_feature(shap_values, ["a", "b"])
    assert result["a"] == 1.0
    assert result["b"] == 5.0


def test_explain_single_prediction_is_sorted_by_magnitude():
    class DummyModel:
        pass

    row = pd.DataFrame({"rolling_avg_pts_5": [20.0], "rest": [1]})

    import nba_props.explain as explain_module

    original = explain_module.compute_shap_values
    explain_module.compute_shap_values = lambda model, row: np.array([[0.5, -3.0]])
    try:
        result = explain_single_prediction(DummyModel(), row)
    finally:
        explain_module.compute_shap_values = original

    assert list(result.index) == ["rest", "rolling_avg_pts_5"]
