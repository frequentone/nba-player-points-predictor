"""Model evaluation: MAE comparison against baselines and feature importance."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from nba_props.config import FEATURE_COLUMNS, FEATURE_IMPORTANCE_PLOT, METRICS_PATH, REPORTS_DIR
from nba_props.model import evaluate_mae, rolling_avg_baseline_mae


def compare_to_baselines(xgb_model, linreg_model, test_df: pd.DataFrame, X_test, y_test) -> dict:
    return {
        "rolling_avg_baseline_mae": rolling_avg_baseline_mae(test_df),
        "linear_regression_mae": evaluate_mae(linreg_model, X_test, y_test),
        "xgboost_mae": evaluate_mae(xgb_model, X_test, y_test),
    }


def plot_feature_importance(xgb_model, path=FEATURE_IMPORTANCE_PLOT) -> None:
    importances = pd.Series(xgb_model.feature_importances_, index=FEATURE_COLUMNS).sort_values()

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    importances.plot.barh(ax=ax)
    ax.set_xlabel("Feature importance")
    ax.set_title("XGBoost feature importance -- points prediction")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_metrics(metrics: dict, path=METRICS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)


def print_report(metrics: dict) -> None:
    print("MAE comparison (lower is better):")
    for name, mae in metrics.items():
        print(f"  {name:28s} {mae:.3f}")
