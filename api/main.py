"""
FastAPI application for the Turbofan Engine Predictive Maintenance project.

This API accepts already transformed / feature-engineered sensor records.
It delegates predictions to pipeline.prediction_pipeline, which loads the
production model and applies the saved training imputer and feature order.

Run from the project root:
    uvicorn turbofan_predictive_maintenance.api.main:app --reload

Swagger documentation:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from turbofan_predictive_maintenance.pipeline.prediction_pipeline import (
    DEFAULT_MODEL_PATH,
    TurbofanPredictionPipeline,
    PredictionPipelineError,
)

LOGGER = logging.getLogger("turbofan_api")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


class PredictionRequest(BaseModel):
    """Input records must contain the model's engineered feature columns."""

    records: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        description=(
            "One or more transformed feature records. Include 'unit' and "
            "'cycle' when sending engine histories."
        ),
    )
    latest_only: bool = Field(
        default=True,
        description=(
            "When true, predict only the latest cycle for each unit. "
            "When false, predict every supplied row."
        ),
    )


class PredictionItem(BaseModel):
    """One predicted engine-cycle result."""

    predicted_RUL: float
    maintenance_status: str
    unit: int | None = None
    cycle: int | None = None


class PredictionResponse(BaseModel):
    """API response containing model information and predictions."""

    model: str
    prediction_count: int
    predictions: list[dict[str, Any]]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the production model once when the API starts."""
    model_path = Path(DEFAULT_MODEL_PATH)

    try:
        app.state.predictor = TurbofanPredictionPipeline(model_path=model_path)
        LOGGER.info("Prediction model loaded successfully.")
    except Exception:
        LOGGER.exception("Could not initialize the prediction model.")
        # Let startup fail clearly rather than starting an API that cannot predict.
        raise

    yield

    LOGGER.info("Turbofan prediction API is shutting down.")


app = FastAPI(
    title="Turbofan Engine Predictive Maintenance API",
    description=(
        "Predict remaining useful life (RUL) for turbofan engines using "
        "the promoted NASA C-MAPSS FD004 machine-learning model. "
        "Input records must already be transformed and feature-engineered."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", tags=["General"])
def root() -> dict[str, str]:
    """Basic API welcome endpoint."""
    return {
        "message": "Turbofan Predictive Maintenance API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["General"])
def health_check() -> dict[str, str]:
    """Report whether the API and its prediction model are ready."""
    predictor = getattr(app.state, "predictor", None)

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not loaded.",
        )

    return {
        "status": "healthy",
        "model_status": "loaded",
        "model": predictor.model_metadata.get(
            "selected_model", predictor.estimator.__class__.__name__
        ),
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Predictions"],
)
def predict(request: PredictionRequest) -> PredictionResponse:
    """
    Generate RUL predictions from transformed feature records.

    Send an engine's feature-engineered cycle history to receive its latest
    prediction, or set latest_only=false to predict all supplied records.
    """
    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available.",
        )

    try:
        input_df = pd.DataFrame(request.records)

        result_df = predictor.predict_dataframe(
            input_df,
            latest_only=request.latest_only,
        )

        # Convert NumPy/Pandas scalar values to JSON-compatible Python values.
        result_records = result_df.where(pd.notna(result_df), None).to_dict(
            orient="records"
        )

        model_name = predictor.model_metadata.get(
            "selected_model", predictor.estimator.__class__.__name__
        )

        return PredictionResponse(
            model=model_name,
            prediction_count=len(result_records),
            predictions=result_records,
        )

    except (PredictionPipelineError, ValueError, TypeError) as exc:
        LOGGER.warning("Invalid prediction request: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Unexpected prediction error.")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal server error.",
        ) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "turbofan_predictive_maintenance.api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
