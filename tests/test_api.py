from datetime import datetime, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import main


class FakeMongoDB:
    def __init__(self):
        self.sensor_records = []
        self.prediction_records = []
        self.connected = False

    def test_connection(self):
        self.connected = True
        return True

    def save_sensor_data(self, records):
        self.sensor_records.extend(records)
        return len(records)

    def save_predictions(self, records):
        self.prediction_records.extend(records)
        return len(records)

    def get_predictions(self, unit_id=None, limit=100):
        records = self.prediction_records
        if unit_id is not None:
            records = [r for r in records if r.get("unit") == unit_id]
        records = sorted(
            records,
            key=lambda r: r.get("created_at", datetime.min.replace(tzinfo=timezone.utc)),
            reverse=True,
        )
        return records[:limit]

    def close(self):
        pass


class FakePredictionPipeline:
    def __init__(self, model_path=None):
        self.model_path = model_path

    def predict(self, input_df, latest_only=True):
        # Mimics the output contract expected by the FastAPI endpoint.
        result = input_df.copy()
        if latest_only and "unit" in result.columns and "cycle" in result.columns:
            result = (
                result.sort_values("cycle")
                .groupby("unit", as_index=False)
                .tail(1)
            )
        result = result[["unit"]].copy()
        result["predicted_RUL"] = 42.5
        result["maintenance_status"] = "Warning"
        return result.reset_index(drop=True)


@pytest.fixture
def client(monkeypatch):
    fake_db = FakeMongoDB()

    monkeypatch.setattr(main, "MongoDBClient", lambda: fake_db)
    monkeypatch.setattr(
        main,
        "TurbofanPredictionPipeline",
        FakePredictionPipeline,
    )

    with TestClient(main.app) as test_client:
        test_client.fake_db = fake_db
        yield test_client


def test_home_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "running" in response.json()["message"].lower()


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["api"] == "healthy"
    assert body["mongodb"] is True
    assert body["model"] is True


def test_predict_saves_sensor_data_and_predictions(client):
    payload = {
        "records": [
            {"unit": 1, "cycle": 10, "sensor_1": 0.12},
            {"unit": 1, "cycle": 11, "sensor_1": 0.15},
            {"unit": 2, "cycle": 8, "sensor_1": 0.20},
        ],
        "latest_only": True,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["sensor_records_saved"] == 3
    assert body["predictions_saved"] == 2
    assert len(body["predictions"]) == 2

    assert len(client.fake_db.sensor_records) == 3
    assert len(client.fake_db.prediction_records) == 2
    assert all("created_at" in row for row in client.fake_db.sensor_records)
    assert all("created_at" in row for row in client.fake_db.prediction_records)


def test_get_predictions_returns_saved_records(client):
    client.post(
        "/predict",
        json={
            "records": [{"unit": 5, "cycle": 20, "sensor_1": 0.3}],
            "latest_only": True,
        },
    )

    response = client.get("/predictions")

    assert response.status_code == 200
    results = response.json()
    assert len(results) == 1
    assert results[0]["unit"] == 5
    assert results[0]["predicted_RUL"] == 42.5


def test_get_predictions_by_engine(client):
    client.post(
        "/predict",
        json={
            "records": [
                {"unit": 5, "cycle": 20, "sensor_1": 0.3},
                {"unit": 6, "cycle": 15, "sensor_1": 0.4},
            ],
            "latest_only": True,
        },
    )

    response = client.get("/predictions/5")

    assert response.status_code == 200
    results = response.json()
    assert len(results) == 1
    assert results[0]["unit"] == 5


def test_prediction_limit_validation(client):
    response = client.get("/predictions?limit=0")
    assert response.status_code == 400

    response = client.get("/predictions?limit=1001")
    assert response.status_code == 400
