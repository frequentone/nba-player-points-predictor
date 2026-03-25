import pandas as pd

from nba_props.embeddings import add_player_target_encoding


def _toy_df():
    return pd.DataFrame(
        {
            "Player_ID": [1, 1, 1, 2, 2],
            "GAME_DATE": pd.to_datetime(
                ["2026-01-01", "2026-01-03", "2026-01-05", "2026-01-02", "2026-01-04"]
            ),
            "PTS": [10, 20, 30, 40, 5],
        }
    )


def test_target_encoding_does_not_leak_current_game():
    df = add_player_target_encoding(_toy_df(), smoothing=10)
    # Player 1's third game (PTS=30) must not use its own value.
    row = df[(df["Player_ID"] == 1) & (df["PTS"] == 30)].iloc[0]
    assert row["player_scoring_encoded"] != 30


def test_low_sample_player_shrinks_toward_league_mean():
    """A player with only 1 prior game (an outlier 40-point game) should sit
    much closer to the league mean than to that single-game average, since
    one game is a weak estimate of true scoring level."""
    df = add_player_target_encoding(_toy_df(), smoothing=10)
    # Player 2's second game: only one prior game (PTS=40) to go on.
    row = df[(df["Player_ID"] == 2) & (df["GAME_DATE"] == "2026-01-04")].iloc[0]
    league_mean_at_that_point = df.loc[df["GAME_DATE"] < "2026-01-04", "PTS"].mean()
    assert abs(row["player_scoring_encoded"] - league_mean_at_that_point) < abs(row["player_scoring_encoded"] - 40)


def test_no_missing_values_after_encoding():
    df = add_player_target_encoding(_toy_df())
    assert df["player_scoring_encoded"].notna().all()
