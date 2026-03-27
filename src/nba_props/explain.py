"""SHAP-based model explanations.

XGBoost's built-in feature_importances_ (see nba_props.evaluate) only says
how much a feature was used across all trees on average -- it can't say
whether high usagePercentage pushes a specific prediction up or down, or by
how much. SHAP values decompose each individual prediction into a per-feature
contribution, which is what actually explains a given output rather than the
model in aggregate.

Run as: python -m nba_props.explain
"""

import joblib
import numpy as np
import pandas as pd
import shap

from nba_props.config import MODEL_PATH, REPORTS_DIR
from nba_props.dataset import get_xy, load_engineered_data, temporal_train_test_split


def compute_shap_values(model, X: pd.DataFrame) -> np.ndarray:
    explainer = shap.TreeExplainer(model)
    return explainer.shap_values(X)


def mean_abs_shap_by_feature(shap_values: np.ndarray, feature_names) -> pd.Series:
    return pd.Series(np.abs(shap_values).mean(axis=0), index=feature_names).sort_values(ascending=False)


def explain_single_prediction(model, row: pd.DataFrame) -> pd.Series:
    """Per-feature SHAP contribution for one row, e.g. one player's upcoming game."""
    shap_values = compute_shap_values(model, row)
    return pd.Series(shap_values[0], index=row.columns).sort_values(key=abs, ascending=False)


def save_summary_plot(shap_values: np.ndarray, X: pd.DataFrame, path=None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = path or (REPORTS_DIR / "shap_summary.png")
    path.parent.mkdir(parents=True, exist_ok=True)

    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def main():
    df = load_engineered_data()
    _, test_df = temporal_train_test_split(df)
    X_test, _ = get_xy(test_df)

    model = joblib.load(MODEL_PATH)
    shap_values = compute_shap_values(model, X_test)

    importance = mean_abs_shap_by_feature(shap_values, X_test.columns)
    print("Mean |SHAP value| by feature (average impact on a single prediction):")
    print(importance.to_string())

    save_summary_plot(shap_values, X_test)


if __name__ == "__main__":
    main()
