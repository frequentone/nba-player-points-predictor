"""REST API for the points predictor, as an alternative to the Streamlit UI
for programmatic/service-to-service use.

Run with: uvicorn api:app --reload
Docs at:  http://127.0.0.1:8000/docs
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from nba_props.predict import predict_points

app = FastAPI(
    title="NBA Points Predictor API",
    description="Predicts a player's points for an upcoming game given the opponent and rest.",
    version="0.1.0",
)


class PredictionRequest(BaseModel):
    player: str = Field(..., examples=["Jaylen Brown"])
    opponent: str = Field(..., min_length=2, max_length=3, examples=["DEN"])
    rest_days: int = Field(1, ge=0, le=10)
    is_home: bool = True


class PredictionResponse(BaseModel):
    player: str
    opponent: str
    predicted_points: float
    range_low: float
    range_high: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    try:
        return predict_points(request.player, request.opponent, request.rest_days, request.is_home)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
