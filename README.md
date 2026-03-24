# NBA Player Points Predictor

Predicts how many points an NBA player will score in an upcoming game, using
only information available before tip-off. Built as a supervised regression
problem on the 2025-26 season, with an XGBoost model as the final predictor.

```
Jaylen Brown vs DEN: 32.0 points (likely range 28.0-35.9)
```

## Why this exists

Points scored is noisy and depends on a mix of a player's recent form, their
role on the team, and how tough the matchup is. This project builds a model
that combines all three instead of just eyeballing a season average, and is
honest about how far a model like this actually gets — see
[Results](#results) below.

## Approach

- **Model**: XGBoost regression, chosen over Linear Regression (points scored
  is non-linear — e.g. usage% interacts multiplicatively with opponent
  defense, not additively), Random Forest (boosting beats bagging on this
  kind of structured tabular data), and neural nets (~7,000 rows is too small
  to outperform gradient boosting).
- **Architecture**: one global model across all players (`Player_ID` as a
  feature) rather than a model per player, trading player-specific precision
  for far more training data and the ability to learn cross-player patterns.
- **Validation**: a temporal train/test split (train on Nov 2025–Feb 2026,
  test on Mar 2026 onward) instead of a random split, and
  `TimeSeriesSplit` instead of k-fold during hyperparameter search. Both
  exist for the same reason: this is time-series data where features are
  computed from a player's own history, so a random split would let the
  model train on a March game and get evaluated on a November game — i.e.
  partly train on the future.
- **Leakage removed**: in-game stats like `MIN`/`REB`/`AST` are dropped from
  the model's inputs. They're only known *after* the game being predicted has
  been played, so a model trained on them looks great offline and is useless
  in practice. See `docs/` for the full story of how that leakage was found.

## Results

| Model | Test MAE |
|---|---|
| Rolling 5-game average (no model) | 4.72 |
| Linear Regression | 4.68 |
| **XGBoost (tuned)** | **~3.9–4.0** |

MAE (mean absolute error) is in points. A MAE of ~4 means a player projected
for 25 points typically lands somewhere in the low-20s to high-20s. That beats
the naive baseline, but it's not precise enough to be useful for anything
that needs sub-point accuracy — this is a learning project on a single
season of data, not a production betting model.

![Feature importance](docs/feature_importance.png)

`rolling_avg_pts_5` dominates, which matches intuition: recent form is the
single strongest predictor of what a player scores next. `Player_ID` ranks
near the bottom — a known limitation, since a raw integer ID carries no
learned meaning about a player's skill (see [Next steps](#next-steps)).

## Project layout

```
src/nba_props/
  data_collection.py   NBA API fetch pipeline -> data/main_data.csv
  features.py          season_avg_pts, rolling_std_pts, leakage removal
  dataset.py           loading + temporal train/test split
  model.py             baselines, XGBoost training, prediction intervals
  tune.py              GridSearchCV + TimeSeriesSplit hyperparameter search
  evaluate.py          MAE comparison, feature importance plot
  train.py             end-to-end training entry point
  predict.py           CLI: player + opponent -> predicted points
app.py                 Streamlit UI for predict.py
data/main_data.csv     cached, pre-processed 2025-26 season data
docs/                  full build log (methodology, bugs hit, decisions made)
tests/                 unit tests for feature engineering and splitting
```

## Usage

```bash
pip install -r requirements.txt
pip install -e .

# Train the model and print MAE comparison + feature importance plot
python -m nba_props.train

# Re-run the hyperparameter search
python -m nba_props.tune

# Predict from the command line
python -m nba_props.predict --player "Jaylen Brown" --opponent DEN --rest 2 --home

# Or launch the interactive UI
streamlit run app.py
```

Re-fetching the source data (`python -m nba_props.data_collection`) hits the
NBA API for every game in the season and takes a while — most development
should just use the cached `data/main_data.csv`.

## Next steps

Documented in `docs/` as the natural continuation of this work:

- Replace raw `Player_ID` with a learned embedding or target-encoded scoring
  history, so player identity carries real signal instead of an arbitrary ID.
- Expand to 2+ seasons of data to improve generalization.
- Add position-based features — centers and guards have different scoring
  profiles that a single global model currently blends together.
- Track MAE per player tier (high scorers vs. role players) to find where
  the model is weakest.

## Development notes

`docs/` contains the full build log: why each feature was kept or rejected,
the data-leakage bug that inflated MAE from 3.92 to a false 3.13, and every
other dead end hit along the way. Worth reading if you want the reasoning
behind a specific design choice in the code above.
