"""Fetches season data from the NBA API and builds main_data.csv.

This reproduces the pipeline described in docs/ in three stages:
1. Filter to a stable pool of players via season-long LeagueDashPlayerStats.
2. Fetch per-game advanced box scores (BoxScoreAdvancedV3) for every game
   those players appear in, to get pace/usage/defensive-rating context.
3. Self-join each player row to their opponent's team row to attach
   opp_defensiveRating, then compute rest/rolling averages/is_home.

This is slow (one API call per game, ~1200 games, rate-limited) and its
output is exactly data/main_data.csv, so it only needs to be re-run when
pulling a new season or extending the date range -- normal development
should just load the cached CSV via nba_props.dataset.
"""

import time

import pandas as pd
from nba_api.stats.endpoints import BoxScoreAdvancedV3, LeagueDashPlayerStats, LeagueGameLog

from nba_props.config import RAW_DATA_PATH

MIN_PER_GAME_THRESHOLD = 25
PTS_PER_GAME_THRESHOLD = 10
API_SLEEP_SECONDS = 1  # raised from 0.5 after mid-run ReadTimeoutErrors


def filter_eligible_players(season: str = "2025-26") -> pd.DataFrame:
    """Keep only players who log real minutes and score at a meaningful rate.

    Low-minute players are noisy in every stat -- their rows add variance
    without much signal and make the model harder to fit. The points
    threshold ensures the target actually has a range worth learning.
    """
    playerdata = LeagueDashPlayerStats(season=season).get_data_frames()[0]
    playerdata["avg_min"] = playerdata["MIN"] / playerdata["GP"]
    playerdata["avg_pts"] = playerdata["PTS"] / playerdata["GP"]
    return playerdata[
        (playerdata["avg_min"] >= MIN_PER_GAME_THRESHOLD) & (playerdata["avg_pts"] >= PTS_PER_GAME_THRESHOLD)
    ]


def fetch_game_logs(season: str = "2025-26") -> pd.DataFrame:
    return LeagueGameLog(season=season, player_or_team_abbreviation="P").get_data_frames()[0]


def fetch_advanced_boxscores(game_ids) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-game advanced box scores: frame[0] is player rows, frame[1] is team rows.

    Wrapped in try/except because a handful of game IDs fail mid-run
    (ReadTimeoutError) without it being worth aborting the whole fetch --
    those games are simply absent from the final dataset.
    """
    player_frames, team_frames = [], []
    for game_id in game_ids:
        try:
            stats = BoxScoreAdvancedV3(game_id=game_id)
            player_frames.append(stats.get_data_frames()[0])
            team_frames.append(stats.get_data_frames()[1])
        except Exception as exc:
            print(f"Failed for game {game_id}: {exc}")
        time.sleep(API_SLEEP_SECONDS)
    return pd.concat(player_frames, ignore_index=True), pd.concat(team_frames, ignore_index=True)


def attach_opponent_defensive_rating(player_adv: pd.DataFrame, team_adv: pd.DataFrame) -> pd.DataFrame:
    """Self-join team-level rows onto player rows to get the *opponent's* rating.

    team_adv has two rows per game (one per team). Renaming its columns to
    opp_* and merging on gameId gives every player row both teams' data;
    filtering to teamId != oppTeamId keeps only the opponent's row.
    """
    team_adv = team_adv.rename(columns={"teamId": "oppTeamId", "defensiveRating": "opp_defensiveRating"})
    temp = pd.merge(player_adv, team_adv, on="gameId")
    return temp[temp["teamId"] != temp["oppTeamId"]]


def add_rest_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["Player_ID", "GAME_DATE"]).copy()
    df["rest"] = df.groupby("Player_ID")["GAME_DATE"].diff().dt.days
    df["rolling_avg_pts_5"] = df.groupby("Player_ID")["PTS"].transform(lambda s: s.shift(1).rolling(5).mean())
    df["rolling_avg_pts_10"] = df.groupby("Player_ID")["PTS"].transform(lambda s: s.shift(1).rolling(10).mean())
    df["is_home"] = df["MATCHUP"].str.contains("vs.").astype(int)
    return df


def build_main_dataset(season: str = "2025-26") -> pd.DataFrame:
    eligible = filter_eligible_players(season)
    logs = fetch_game_logs(season)
    logs = logs[logs["Player_ID"].isin(eligible["PLAYER_ID"])]

    game_ids = pd.to_numeric(logs["Game_ID"]).unique()
    player_adv, team_adv = fetch_advanced_boxscores(game_ids)
    player_adv["gameId"] = pd.to_numeric(player_adv["gameId"])
    team_adv["gameId"] = pd.to_numeric(team_adv["gameId"])

    merged = attach_opponent_defensive_rating(player_adv, team_adv)
    main = pd.merge(logs, merged, left_on=["Game_ID", "Player_ID"], right_on=["gameId", "personId"])
    main = add_rest_and_rolling_features(main)
    main = main.dropna()
    return main


def main():
    df = build_main_dataset()
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Saved {len(df)} rows to {RAW_DATA_PATH}")


if __name__ == "__main__":
    main()
