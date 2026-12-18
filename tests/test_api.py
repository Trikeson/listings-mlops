import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import app
from cols import cols
from model import save_pipe


@pytest.fixture
def client(monkeypatch, pipe, tmp_path):
    path = tmp_path / "model.pkl"
    save_pipe(pipe, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    with TestClient(app) as c:
        yield c


def test_predict(client, pipe):
    row = {
        "latitude": 51.51,
        "longitude": -0.12,
        "accommodates": 2,
        "bathrooms": 1,
        "bedrooms": 1,
        "beds": 1,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Camden",
        "property_type": "Entire rental unit",
        "room_type": "Private room",
    }

    res = client.post("/predict", json=row)
    pred = pipe.predict(pd.DataFrame([row], columns=cols))[0]
    assert res.status_code == 200
    assert res.json() == {"price": round(float(pred), 2)}


def test_bad_request(client):
    res = client.post("/predict", json={"latitude": 51.5, "accommodates": -1})
    assert res.status_code == 422
