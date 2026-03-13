import pandas as pd

from nba_props.dataset import temporal_train_test_split


def test_temporal_split_has_no_date_overlap():
    df = pd.DataFrame(
        {
            "GAME_DATE": pd.to_datetime(
                ["2026-01-15", "2026-02-27", "2026-02-28", "2026-03-01", "2026-03-15"]
            ),
            "PTS": [10, 20, 30, 40, 50],
        }
    )
    train, test = temporal_train_test_split(df)

    assert train["GAME_DATE"].max() < test["GAME_DATE"].min()
    assert len(train) + len(test) == len(df)


def test_temporal_split_is_not_random():
    """Every train row must come chronologically before every test row."""
    df = pd.DataFrame(
        {
            "GAME_DATE": pd.date_range("2025-11-01", periods=30, freq="5D"),
            "PTS": range(30),
        }
    )
    train, test = temporal_train_test_split(df)

    assert not train.empty
    assert not test.empty
    assert train["GAME_DATE"].max() < test["GAME_DATE"].min()
