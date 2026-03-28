"""Prediction interface: player + upcoming opponent -> predicted points + range.

This is the "build a prediction interface" item from docs/'s next steps. It
reuses whatever form a player is already in (their latest rolling stats from
main_data.csv) and the opponent's typical defensive rating/pace, since a
future game has no box score of its own yet to compute those from.

CLI usage:
    python -m nba_props.predict --player "Jaylen Brown" --opponent DEN --rest 2 --home
"""

import argparse

import joblib
import pandas as pd

from nba_props.config import FEATURE_COLUMNS, MODEL_PATH, QUANTILE_MODEL_PATH
from nba_props.dataset import load_engineered_data
from nba_props.quantile_model import predict_quantiles


def _opponent_abbreviation(matchup: str) -> str:
    return matchup.split()[-1]


def latest_player_form(df: pd.DataFrame, player_name: str) -> pd.Series:
    rows = df[df["PLAYER_NAME"].str.lower() == player_name.lower()]
    if rows.empty:
        raise ValueError(f"No data found for player '{player_name}'")
    return rows.sort_values("GAME_DATE").iloc[-1]


def opponent_context(df: pd.DataFrame, opponent_abbr: str) -> pd.Series:
    """Average defensive rating / pace this team has shown as an opponent this season."""
    df = df.copy()
    df["opp_abbr"] = df["MATCHUP"].apply(_opponent_abbreviation)
    rows = df[df["opp_abbr"].str.upper() == opponent_abbr.upper()]
    if rows.empty:
        raise ValueError(f"No data found for opponent '{opponent_abbr}'")
    return rows[["opp_defensiveRating", "pace"]].mean()


def build_feature_row(df: pd.DataFrame, player_name: str, opponent_abbr: str, rest_days: int, is_home: bool):
    player_row = latest_player_form(df, player_name)
    opp = opponent_context(df, opponent_abbr)

    features = {
        "player_scoring_encoded": player_row["player_scoring_encoded"],
        "rest": rest_days,
        "rolling_avg_pts_5": player_row["rolling_avg_pts_5"],
        "rolling_std_pts": player_row["rolling_std_pts"],
        "season_avg_pts": player_row["season_avg_pts"],
        "is_home": int(is_home),
        "usagePercentage": player_row["usagePercentage"],
        "opp_defensiveRating": opp["opp_defensiveRating"],
        "pace": opp["pace"],
    }
    return pd.DataFrame([features])[FEATURE_COLUMNS]


def predict_points(player_name: str, opponent_abbr: str, rest_days: int, is_home: bool) -> dict:
    df = load_engineered_data()
    model = joblib.load(MODEL_PATH)
    quantile_model = joblib.load(QUANTILE_MODEL_PATH)

    X = build_feature_row(df, player_name, opponent_abbr, rest_days, is_home)
    point_estimate = float(model.predict(X)[0])

    # Learned per-prediction interval (10th/90th percentile) instead of a
    # constant +/- MAE band -- see nba_props.quantile_model.
    quantiles = predict_quantiles(quantile_model, X)
    low, high = float(quantiles["p10"].iloc[0]), float(quantiles["p90"].iloc[0])
    return {
        "player": player_name,
        "opponent": opponent_abbr.upper(),
        "predicted_points": round(point_estimate, 1),
        "range_low": round(max(0.0, low), 1),
        "range_high": round(high, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Predict a player's points for an upcoming game.")
    parser.add_argument("--player", required=True, help="Player full name, e.g. 'Jaylen Brown'")
    parser.add_argument("--opponent", required=True, help="Opponent team abbreviation, e.g. 'DEN'")
    parser.add_argument("--rest", type=int, default=1, help="Days of rest since the player's last game")
    parser.add_argument("--home", action="store_true", help="Set if this is a home game")
    args = parser.parse_args()

    result = predict_points(args.player, args.opponent, args.rest, args.home)
    print(
        f"{result['player']} vs {result['opponent']}: "
        f"{result['predicted_points']} points "
        f"(80% interval: {result['range_low']}-{result['range_high']})"
    )


if __name__ == "__main__":
    main()
