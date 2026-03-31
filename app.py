"""Streamlit demo for the points-prediction model.

Run with: streamlit run app.py
"""

import streamlit as st

from nba_props.dataset import load_engineered_data
from nba_props.predict import predict_points

st.set_page_config(page_title="NBA Points Predictor", page_icon="🏀")
st.title("🏀 NBA Player Points Predictor")
st.caption("XGBoost model trained on the 2025-26 season · see docs/ for the full build log")


@st.cache_data
def get_player_names():
    df = load_engineered_data()
    return sorted(df["PLAYER_NAME"].unique())


player = st.selectbox("Player", get_player_names())
opponent = st.text_input("Opponent team abbreviation", value="DEN", max_chars=3).upper()
col1, col2 = st.columns(2)
rest_days = col1.number_input("Days of rest", min_value=0, max_value=10, value=1)
is_home = col2.checkbox("Home game", value=True)

if st.button("Predict"):
    try:
        result = predict_points(player, opponent, rest_days, is_home)
        st.metric("Predicted points", result["predicted_points"])
        st.write(
            f"80% interval (learned quantile regression): "
            f"**{result['range_low']} - {result['range_high']}** points"
        )
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.info("Run `python -m nba_props.train` first to produce the model artifact.")
