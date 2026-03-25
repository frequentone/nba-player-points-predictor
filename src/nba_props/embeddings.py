"""Player identity encoding.

Raw Player_ID consistently ranked as the least useful feature (0.6-3.8%
importance in the build log) because an arbitrary integer carries no learned
meaning. This module replaces it with a regularized target encoding: each
player's historical scoring average, shrunk toward the league mean in
proportion to how few games they have on record.

Shrinkage matters here specifically because of the season-long call-up/trade
pattern in this dataset (1 to 73 games per player) -- a player with 3 games
and a hot streak would otherwise get an extreme, overconfident encoding.
"""

import pandas as pd

from nba_props.config import TARGET

SMOOTHING_PRIOR_GAMES = 10  # equivalent "pseudo-games" of league-average pull


def add_player_target_encoding(df: pd.DataFrame, smoothing: int = SMOOTHING_PRIOR_GAMES) -> pd.DataFrame:
    """Add `player_scoring_encoded`: a shrinkage-adjusted per-player scoring average.

    Uses only strictly prior games (shift(1)) per player, so a row is never
    encoded using its own outcome. Rows with little player history lean
    toward the league-wide expanding mean; rows with a long track record lean
    toward that player's own average.
    """
    df = df.sort_values(["Player_ID", "GAME_DATE"]).copy()

    prior_pts = df.groupby("Player_ID")[TARGET].shift(1)
    league_expanding_mean = prior_pts.expanding().mean()

    grouped = prior_pts.groupby(df["Player_ID"])
    player_count = grouped.cumcount()
    player_mean = grouped.expanding().mean().reset_index(level=0, drop=True)

    weight = player_count / (player_count + smoothing)
    df["player_scoring_encoded"] = weight * player_mean + (1 - weight) * league_expanding_mean
    # First game overall has no league prior yet either; back-fill with the
    # global raw mean so this row isn't dropped for a reason unrelated to the
    # player's own history.
    df["player_scoring_encoded"] = df["player_scoring_encoded"].fillna(df[TARGET].mean())
    return df
