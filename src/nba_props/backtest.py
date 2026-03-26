"""Walk-forward backtesting across multiple month-long folds.

The single Nov-Feb/Mar-onward split in nba_props.dataset answers "does this
generalize once"; it doesn't say whether that held up all season or got
lucky on one particular cutoff. This module retrains on an expanding window
and evaluates one calendar month at a time, so a model that quietly degrades
as the season progresses (e.g. because usage patterns shift after the trade
deadline) would show up as a rising MAE trend instead of a single average.

Run as: python -m nba_props.backtest
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from nba_props.config import REPORTS_DIR
from nba_props.dataset import get_xy, load_engineered_data
from nba_props.model import evaluate_mae, rolling_avg_baseline_mae, train_xgb_model


def expanding_window_folds(df: pd.DataFrame, min_train_months: int = 2):
    """Yield (train_df, test_df) pairs, one per calendar month after the warm-up period.

    Each fold trains on everything before that month and tests on that month
    alone -- an expanding window, never a fixed-size one, since there's no
    reason to throw away earlier games as the season goes on.
    """
    months = sorted(df["GAME_DATE"].dt.to_period("M").unique())
    for month in months[min_train_months:]:
        month_start = month.to_timestamp()
        month_end = (month + 1).to_timestamp()
        train_df = df[df["GAME_DATE"] < month_start]
        test_df = df[(df["GAME_DATE"] >= month_start) & (df["GAME_DATE"] < month_end)]
        if len(train_df) == 0 or len(test_df) == 0:
            continue
        yield str(month), train_df, test_df


def run_backtest(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = df if df is not None else load_engineered_data()

    rows = []
    for month, train_df, test_df in expanding_window_folds(df):
        X_train, y_train = get_xy(train_df)
        X_test, y_test = get_xy(test_df)

        model = train_xgb_model(X_train, y_train)
        rows.append(
            {
                "month": month,
                "train_games": len(train_df),
                "test_games": len(test_df),
                "baseline_mae": rolling_avg_baseline_mae(test_df),
                "xgboost_mae": evaluate_mae(model, X_test, y_test),
            }
        )
    return pd.DataFrame(rows)


def plot_backtest(results: pd.DataFrame, path=None) -> None:
    path = path or (REPORTS_DIR / "backtest_mae_by_month.png")
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(results["month"], results["baseline_mae"], marker="o", label="Rolling avg baseline")
    ax.plot(results["month"], results["xgboost_mae"], marker="o", label="XGBoost")
    ax.set_ylabel("MAE (points)")
    ax.set_title("Walk-forward MAE by month")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    results = run_backtest()
    print(results.to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(REPORTS_DIR / "backtest_results.csv", index=False)
    with open(REPORTS_DIR / "backtest_summary.json", "w") as f:
        json.dump(
            {
                "mean_xgboost_mae": results["xgboost_mae"].mean(),
                "mean_baseline_mae": results["baseline_mae"].mean(),
                "worst_month": results.loc[results["xgboost_mae"].idxmax(), "month"],
            },
            f,
            indent=2,
        )
    plot_backtest(results)


if __name__ == "__main__":
    main()
