from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_a_point_estimate_and_range():
    response = client.post(
        "/predict",
        json={"player": "Jaylen Brown", "opponent": "DEN", "rest_days": 2, "is_home": True},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["range_low"] <= body["predicted_points"] <= body["range_high"]


def test_predict_unknown_player_returns_404():
    response = client.post("/predict", json={"player": "Nobody Fake", "opponent": "DEN"})
    assert response.status_code == 404
