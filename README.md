# NBA Player Points Predictor

[![CI](https://github.com/frequentone/nba-player-points-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/frequentone/nba-player-points-predictor/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Predicts how many points an NBA player will score in an upcoming game, using
only information available before tip-off. Built as a supervised regression
problem on the 2025-26 season, with an XGBoost model as the final predictor,
a regularized player embedding, walk-forward backtesting, SHAP explanations,
and learned prediction intervals instead of a naive error band.

```
Jaylen Brown vs DEN: 30.7 points (80% interval: 24.4-37.4)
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
- **Architecture**: one global model across all players rather than a model
  per player, trading player-specific precision for far more training data
  and the ability to learn cross-player patterns.
- **Player identity**: raw `Player_ID` consistently ranked as the least
  useful feature (0.6–3.8% importance), since an arbitrary integer carries no
  learned meaning. It's replaced with `player_scoring_encoded` — a
  regularized target encoding of each player's scoring history, shrunk
  toward the league mean in proportion to how few games they have on record
  (see `nba_props.embeddings`). That matters specifically because this
  dataset has players with anywhere from 1 to 73 games logged; a 3-game hot
  streak shouldn't get treated the same as a 60-game track record.
- **Validation**: a temporal train/test split (train on Nov 2025–Feb 2026,
  test on Mar 2026 onward) instead of a random split, and `TimeSeriesSplit`
  instead of k-fold during hyperparameter search. Both exist for the same
  reason: this is time-series data where features are computed from a
  player's own history, so a random split would let the model train on a
  March game and get evaluated on a November game — i.e. partly train on
  the future.
- **Leakage removed**: in-game stats like `MIN`/`REB`/`AST` are dropped from
  the model's inputs. They're only known *after* the game being predicted has
  been played, so a model trained on them looks great offline and is useless
  in practice. See `docs/` for the full story of how that leakage was found.
- **Robustness**: a single train/test split only proves the model generalized
  once. `nba_props.backtest` retrains on an expanding window and evaluates
  one calendar month at a time, so a model that quietly degrades as the
  season progresses would show up as a rising MAE trend instead of being
  averaged away.
- **Prediction intervals**: instead of a constant `± MAE` band bolted onto a
  point estimate, a second XGBoost model is trained directly on pinball loss
  for the 10th/50th/90th percentiles (`nba_props.quantile_model`), so the
  interval width is itself learned per-prediction from how volatile that
  player/matchup actually is.
- **Explainability**: `nba_props.explain` uses SHAP to decompose an
  individual prediction into per-feature contributions — not just "which
  features matter on average" (the feature-importance plot below) but "why
  did the model predict *this specific* number for *this specific* game."

## Results

| Model | Test MAE |
|---|---|
| Rolling 5-game average (no model) | 4.72 |
| Linear Regression | 4.14 |
| **XGBoost (tuned)** | **~4.0** |

MAE (mean absolute error) is in points. A MAE of ~4 means a player projected
for 25 points typically lands somewhere in the low-20s to high-20s. That beats
the naive baseline, but it's not precise enough to be useful for anything
that needs sub-point accuracy — this is a learning project on a single
season of data, not a production betting model.

![Feature importance](docs/feature_importance.png)

`rolling_avg_pts_5` dominates, which matches intuition: recent form is the
single strongest predictor of what a player scores next.

### Robustness across the season

![Walk-forward MAE by month](docs/backtest_mae_by_month.png)

Retraining on an expanding window and testing one month at a time (instead of
a single Nov–Feb/Mar split) shows the model beats the baseline consistently
from January onward, not just on the one cutoff used for the headline number
above — see `reports/backtest_results.csv` after running `python -m
nba_props.backtest`.

### Why the model predicts what it predicts

![SHAP summary](docs/shap_summary.png)

Each dot is one prediction; color is the feature's value, position is its
pull on that prediction. High `usagePercentage` (red, right side) pushes
predictions up; a tough `opp_defensiveRating` pulls them down. This is a
finer-grained view than the aggregate feature-importance chart above — it
explains individual predictions, not just the model as a whole.

## Project layout

```
src/nba_props/
  data_collection.py   NBA API fetch pipeline -> data/main_data.csv
  embeddings.py         regularized target encoding for player identity
  features.py           season_avg_pts, rolling_std_pts, leakage removal
  dataset.py             loading + temporal train/test split
  model.py               baselines, XGBoost training, naive prediction interval
  quantile_model.py      learned P10/P50/P90 prediction intervals
  tune.py                 GridSearchCV + TimeSeriesSplit hyperparameter search
  backtest.py             walk-forward, expanding-window monthly evaluation
  explain.py              SHAP-based per-prediction explanations
  evaluate.py             MAE comparison, feature importance plot
  train.py                end-to-end training entry point
  predict.py              CLI: player + opponent -> predicted points + range
app.py                   Streamlit UI for predict.py
api.py                   FastAPI service exposing /predict
data/main_data.csv       cached, pre-processed 2025-26 season data
docs/                    full build log (methodology, bugs hit, decisions made)
tests/                   unit tests for every module above
Dockerfile,
docker-compose.yml       containerized API + Streamlit UI
Makefile                 shortcuts for the commands below
```

## Usage

```bash
pip install -r requirements.txt
pip install -e .

# Train both models (point estimate + quantile intervals), print MAE
# comparison, and save a feature-importance plot
python -m nba_props.train

# Re-run the hyperparameter search
python -m nba_props.tune

# Walk-forward backtest across the season
python -m nba_props.backtest

# SHAP explanations for the test set
python -m nba_props.explain

# Predict from the command line
python -m nba_props.predict --player "Jaylen Brown" --opponent DEN --rest 2 --home

# Or launch the interactive UI
streamlit run app.py

# Or the REST API (docs at /docs)
uvicorn api:app --reload
```

All of the above are also available as `make install`, `make train`,
`make tune`, `make backtest`, `make explain`, `make app`, `make api`.

Re-fetching the source data (`python -m nba_props.data_collection`) hits the
NBA API for every game in the season and takes a while — most development
should just use the cached `data/main_data.csv`.

### Running with Docker

```bash
docker compose up --build
```

Starts the FastAPI service on `localhost:8000` and the Streamlit UI on
`localhost:8501`, both built from the same image.

## Next steps

Documented in `docs/` as the natural continuation of this work, still open:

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

Code is linted with `ruff` (`ruff check .`); `.pre-commit-config.yaml` wires
that up as a pre-commit hook if you want it enforced automatically.
