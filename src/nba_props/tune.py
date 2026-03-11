"""Hyperparameter search for the XGBoost model.

Run as a script: python -m nba_props.tune
"""

import json

from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

from nba_props.config import REPORTS_DIR
from nba_props.dataset import get_xy, load_engineered_data, temporal_train_test_split

PARAM_GRID = {
    "n_estimators": [80, 90, 100, 110, 120],
    "max_depth": [4, 5, 6, 7, 8],
    "learning_rate": [0.1, 0.2, 0.3, 0.4, 0.5],
}


def run_search(X_train, y_train) -> GridSearchCV:
    """GridSearchCV with TimeSeriesSplit instead of standard k-fold.

    Standard k-fold shuffles rows across folds at random, which for this
    time-ordered data means training on March rows and validating on
    November rows -- the same future-leaks-into-past problem the train/test
    split avoids. TimeSeriesSplit always validates on folds that come after
    the ones it trained on.
    """
    search = GridSearchCV(
        estimator=XGBRegressor(random_state=42),
        param_grid=PARAM_GRID,
        cv=TimeSeriesSplit(n_splits=5),
        n_jobs=-1,
        scoring="neg_mean_absolute_error",
    )
    search.fit(X_train, y_train)
    return search


def main():
    df = load_engineered_data()
    train_df, _ = temporal_train_test_split(df)
    X_train, y_train = get_xy(train_df)

    search = run_search(X_train, y_train)

    print(f"Best params: {search.best_params_}")
    print(f"Best CV MAE: {-search.best_score_:.3f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "tuning_results.json", "w") as f:
        json.dump(
            {"best_params": search.best_params_, "best_cv_mae": -search.best_score_},
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
