"""Paths and constants shared across the pipeline.

Split dates, the rejected-feature list, and the tuned hyperparameters below are
not arbitrary -- they're the conclusions from the build log in docs/, reached
after comparing several alternatives on held-out MAE. See docs/ for the reasoning.
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

RAW_DATA_PATH = DATA_DIR / "main_data.csv"
MODEL_PATH = MODELS_DIR / "xgb_points_model.joblib"
QUANTILE_MODEL_PATH = MODELS_DIR / "xgb_quantile_model.joblib"
FEATURE_IMPORTANCE_PLOT = REPORTS_DIR / "feature_importance.png"
METRICS_PATH = REPORTS_DIR / "metrics.json"

TARGET = "PTS"

# Temporal split: train on the first ~72% of the season, test on the rest.
# A random split would leak future rows (rolling averages, rest days) into
# training and let the model "see" outcomes it wouldn't have at prediction time.
TRAIN_END_DATE = "2026-02-28"
TEST_START_DATE = "2026-03-01"

# Columns that are only known *after* the game finishes. Including them is
# target leakage -- it inflates offline MAE without being usable at inference
# time, since a real prediction happens before tip-off.
LEAKAGE_COLUMNS = ["MIN", "REB", "AST"]

# rolling_avg_pts_10 is redundant once season_avg_pts is added (both capture
# longer-run scoring level); it consistently scored <1% feature importance
# and dropping it didn't move MAE, so it's excluded from the model inputs.
REDUNDANT_COLUMNS = ["rolling_avg_pts_10"]

IDENTIFIER_COLUMNS = ["PLAYER_NAME", "Player_ID", "Game_ID", "GAME_DATE", "MATCHUP"]

FEATURE_COLUMNS = [
    "player_scoring_encoded",
    "rest",
    "rolling_avg_pts_5",
    "rolling_std_pts",
    "season_avg_pts",
    "is_home",
    "usagePercentage",
    "opp_defensiveRating",
    "pace",
]

# Best hyperparameters found via GridSearchCV over
# n_estimators x max_depth x learning_rate, scored on neg_mean_absolute_error
# with TimeSeriesSplit(n_splits=5) (see nba_props.tune).
BEST_XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.1,
    "random_state": 42,
}
