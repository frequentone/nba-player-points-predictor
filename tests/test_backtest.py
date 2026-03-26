import pandas as pd

from nba_props.backtest import expanding_window_folds


def _toy_df():
    dates = pd.date_range("2025-11-01", "2026-02-15", freq="10D")
    return pd.DataFrame({"GAME_DATE": dates, "PTS": range(len(dates))})


def test_folds_are_expanding_and_non_overlapping():
    folds = list(expanding_window_folds(_toy_df(), min_train_months=1))
    assert len(folds) > 0
    for _, train_df, test_df in folds:
        assert train_df["GAME_DATE"].max() < test_df["GAME_DATE"].min()


def test_train_set_grows_across_folds():
    folds = list(expanding_window_folds(_toy_df(), min_train_months=1))
    train_sizes = [len(train_df) for _, train_df, _ in folds]
    assert train_sizes == sorted(train_sizes)
