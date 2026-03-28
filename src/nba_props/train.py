"""End-to-end training entry point.

Loads main_data.csv, engineers features, does the temporal split, trains the
baseline + XGBoost models, evaluates MAE, saves the model artifact and a
feature-importance plot. Run as: python -m nba_props.train
"""

import joblib

from nba_props.config import MODEL_PATH, QUANTILE_MODEL_PATH
from nba_props.dataset import get_xy, load_engineered_data, temporal_train_test_split
from nba_props.evaluate import compare_to_baselines, plot_feature_importance, print_report, save_metrics
from nba_props.model import train_linear_regression, train_xgb_model
from nba_props.quantile_model import train_quantile_model


def main():
    df = load_engineered_data()
    train_df, test_df = temporal_train_test_split(df)
    print(f"Train rows: {len(train_df)}  Test rows: {len(test_df)}")

    X_train, y_train = get_xy(train_df)
    X_test, y_test = get_xy(test_df)

    linreg_model = train_linear_regression(X_train, y_train)
    xgb_model = train_xgb_model(X_train, y_train)

    metrics = compare_to_baselines(xgb_model, linreg_model, test_df, X_test, y_test)
    print_report(metrics)
    save_metrics(metrics)
    plot_feature_importance(xgb_model)

    quantile_model = train_quantile_model(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(xgb_model, MODEL_PATH)
    joblib.dump(quantile_model, QUANTILE_MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved quantile model to {QUANTILE_MODEL_PATH}")


if __name__ == "__main__":
    main()
