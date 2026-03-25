"""Feature engineering for the points-prediction model.

main_data.csv already contains rest, rolling_avg_pts_5/10, and is_home from the
initial data-collection pass. This module adds the two features that the build
log's leakage/multicollinearity analysis called for afterwards -- season_avg_pts
and rolling_std_pts -- and drops the columns that turned out to be leakage or
redundant. Keeping this as a separate step (instead of baking it into
data_collection) means re-running feature engineering never requires re-hitting
the NBA API.
"""

import pandas as pd

from nba_props.config import LEAKAGE_COLUMNS, REDUNDANT_COLUMNS, TARGET
from nba_props.embeddings import add_player_target_encoding


def add_season_avg_pts(df: pd.DataFrame) -> pd.DataFrame:
    """Expanding mean of PTS up to (not including) each row, per player.

    An expanding mean instead of a fixed window because it reflects the whole
    season's scoring level without dropping short mid-season windows to NaN --
    it only needs one prior game per player to start producing values.
    """
    df = df.sort_values(["Player_ID", "GAME_DATE"]).copy()
    shifted = df.groupby("Player_ID")[TARGET].shift(1)
    df["season_avg_pts"] = shifted.groupby(df["Player_ID"]).expanding().mean().reset_index(level=0, drop=True)
    return df


def add_rolling_std_pts(df: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Rolling std of PTS over the trailing `window` games, per player.

    Captures a player's volatility (streaky vs. consistent scorer) that a
    rolling mean alone can't -- two players can share the same rolling_avg_pts_5
    while one is far more predictable game-to-game.
    """
    df = df.sort_values(["Player_ID", "GAME_DATE"]).copy()
    shifted = df.groupby("Player_ID")[TARGET].shift(1)
    df["rolling_std_pts"] = (
        shifted.groupby(df["Player_ID"]).rolling(window, min_periods=window).std().reset_index(level=0, drop=True)
    )
    return df


def drop_unusable_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop target-leakage columns (MIN/REB/AST) and the redundant 10-game rolling average.

    MIN/REB/AST are only known once the game being predicted has already been
    played, so a model trained with them looks great offline and is useless in
    production. rolling_avg_pts_10 measures the same thing as season_avg_pts
    once that's present and added no accuracy in testing.
    """
    to_drop = [c for c in LEAKAGE_COLUMNS + REDUNDANT_COLUMNS if c in df.columns]
    return df.drop(columns=to_drop)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature-engineering pipeline and drop rows left with NaNs.

    Rows dropped here are the first game of the season for each player (no
    rest/season_avg_pts yet) and the first `window` games needed to fill
    rolling_std_pts. Filling these instead of dropping them would mix a
    genuinely-unknown early-season value with mid-season values computed a
    different way, which is worse than losing a handful of rows.
    """
    df = add_season_avg_pts(df)
    df = add_rolling_std_pts(df)
    df = add_player_target_encoding(df)
    df = drop_unusable_columns(df)
    df = df.dropna().reset_index(drop=True)
    return df
