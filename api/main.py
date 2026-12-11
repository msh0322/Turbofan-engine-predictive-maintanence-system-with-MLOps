
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from turbofan_predictive_maintenance.Database.mongodb_client import (
    MongoDBClient
)
from turbofan_predictive_maintenance.pipeline.prediction_pipeline import (
    DEFAULT_MODEL_PATH,
    TurbofanPredictionPipeline,
)


mongodb = None
prediction_pipeline = None


class PredictionRequest(BaseModel):
    records: list[dict[str, Any]]
    latest_only: bool = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    global mongodb, prediction_pipeline

    mongodb = MongoDBClient()
    mongodb.test_connection()

    prediction_pipeline = TurbofanPredictionPipeline(
        model_path=DEFAULT_MODEL_PATH
    )

    yield

    if mongodb:
        mongodb.close()


app = FastAPI(
    title="Turbofan Predictive Maintenance API",
    description="Predictive maintenance using NASA FD004 data",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def home():
    return {"message": "Turbofan Predictive Maintenance API is running"}


@app.get("/health")
def health():
    return {
        "api": "healthy",
        "mongodb": mongodb.test_connection() if mongodb else False,
        "model": prediction_pipeline is not None
    }


@app.post("/predict")
def predict(request: PredictionRequest):
    if prediction_pipeline is None or mongodb is None:
        raise HTTPException(503, "Application is not ready")

    try:
        import pandas as pd

        input_df = pd.DataFrame(request.records)

        predictions = prediction_pipeline.predict(
            input_df,
            latest_only=request.latest_only
        )

        now = datetime.now(timezone.utc)

        sensor_records = input_df.to_dict(orient="records")

        prediction_records = predictions.to_dict(orient="records")

        for record in sensor_records:
            record["created_at"] = now

        for record in prediction_records:
            record["created_at"] = now

        mongodb.save_sensor_data(sensor_records)
        mongodb.save_predictions(prediction_records)

        return {
            "status": "success",
            "predictions_saved": len(prediction_records),
            "sensor_records_saved": len(sensor_records),
            "predictions": prediction_records
        }

    except Exception as error:
        raise HTTPException(500, detail=str(error))


@app.get("/predictions")
def get_predictions(limit: int = 100):
    if mongodb is None:
        raise HTTPException(503, "Database unavailable")

    if not 1 <= limit <= 1000:
        raise HTTPException(400, "Limit must be between 1 and 1000")

    return mongodb.get_predictions(limit=limit)


@app.get("/predictions/{unit_id}")
def get_engine_predictions(unit_id: int, limit: int = 100):
    if mongodb is None:
        raise HTTPException(503, "Database unavailable")

    if not 1 <= limit <= 1000:
        raise HTTPException(400, "Limit must be between 1 and 1000")

    return mongodb.get_predictions(
        unit_id=unit_id,
        limit=limit
    )
