"""Loading main_data.csv and splitting it into train/test sets."""

from pathlib import Path

import pandas as pd

from nba_props.config import FEATURE_COLUMNS, RAW_DATA_PATH, TARGET, TEST_START_DATE, TRAIN_END_DATE
from nba_props.features import engineer_features


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["GAME_DATE"])
    return df


def load_engineered_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    return engineer_features(load_raw_data(path))


def temporal_train_test_split(df: pd.DataFrame):
    """Split on GAME_DATE instead of randomly.

    Rows in this dataset carry rolling stats computed from earlier games, so a
    random split would let the model train on a March game and evaluate on a
    November game -- i.e. train partly on the future. Splitting on date means
    test rows are always strictly after every training row, which mirrors how
    the model would actually be used: predicting a game before it's played.
    """
    train = df[df["GAME_DATE"] <= TRAIN_END_DATE]
    test = df[df["GAME_DATE"] >= TEST_START_DATE]
    return train, test


def get_xy(df: pd.DataFrame):
    return df[FEATURE_COLUMNS], df[TARGET]
