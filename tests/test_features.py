import pandas as pd

from nba_props.features import add_rolling_std_pts, add_season_avg_pts, drop_unusable_columns, engineer_features


def _toy_df():
    return pd.DataFrame(
        {
            "Player_ID": [1, 1, 1, 1],
            "GAME_DATE": pd.to_datetime(["2026-01-01", "2026-01-03", "2026-01-05", "2026-01-07"]),
            "PTS": [10, 20, 30, 40],
            "MIN": [30, 30, 30, 30],
            "REB": [5, 5, 5, 5],
            "AST": [3, 3, 3, 3],
            "rolling_avg_pts_10": [1.0, 2.0, 3.0, 4.0],
        }
    )


def test_season_avg_pts_uses_only_prior_games():
    df = add_season_avg_pts(_toy_df())
    # First game has no prior data.
    assert pd.isna(df.iloc[0]["season_avg_pts"])
    # Second game's season_avg_pts is the mean of just the first game.
    assert df.iloc[1]["season_avg_pts"] == 10
    # Third game's is the mean of the first two.
    assert df.iloc[2]["season_avg_pts"] == 15


def test_season_avg_pts_does_not_leak_current_game():
    df = add_season_avg_pts(_toy_df())
    # If it leaked, row 1 (PTS=20) would include its own 20 in the average.
    assert df.iloc[1]["season_avg_pts"] != (10 + 20) / 2


def test_rolling_std_pts_requires_full_window():
    df = add_rolling_std_pts(_toy_df(), window=2)
    # First two rows lack two full prior games of history.
    assert pd.isna(df.iloc[0]["rolling_std_pts"])
    assert pd.isna(df.iloc[1]["rolling_std_pts"])
    # Third row has exactly two prior games (10, 20) to compute std from.
    assert df.iloc[2]["rolling_std_pts"] == pd.Series([10, 20]).std()


def test_drop_unusable_columns_removes_leakage_and_redundant_columns():
    df = drop_unusable_columns(_toy_df())
    for col in ["MIN", "REB", "AST", "rolling_avg_pts_10"]:
        assert col not in df.columns


def test_engineer_features_drops_rows_with_no_history():
    engineered = engineer_features(_toy_df())
    # With window=10 by default, none of these 4 toy rows survive.
    assert len(engineered) == 0
