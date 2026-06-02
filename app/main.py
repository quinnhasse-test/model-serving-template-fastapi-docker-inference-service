from contextlib import asynccontextmanager

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from app.model import load_model, predict_batch, predict_single
from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
    VersionResponse,
)

MODEL_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0"
FEATURE_COUNT = 30


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Breast cancer classifier",
    description="Calibrated RandomForest trained on the Wisconsin WDBC dataset.",
    version=MODEL_VERSION,
    lifespan=lifespan,
)

Instrumentator().instrument(app).expose(app)


@app.get("/healthz", response_model=HealthResponse, tags=["ops"])
def healthz():
    """Liveness check."""
    return {"status": "ok"}


@app.get("/version", response_model=VersionResponse, tags=["ops"])
def version():
    """Return model and schema version."""
    return {
        "model_version": MODEL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "feature_count": FEATURE_COUNT,
    }


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest):
    """Classify a single sample. Returns prediction, probability, and class name."""
    return predict_single(req.features)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
def predict_batch_endpoint(req: BatchPredictRequest):
    """Classify up to 100 samples in one request."""
    instances = [r.features for r in req.instances]
    results = predict_batch(instances)
    return {"predictions": results}
