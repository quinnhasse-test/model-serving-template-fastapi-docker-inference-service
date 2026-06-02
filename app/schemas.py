from typing import Annotated

from pydantic import BaseModel, Field

# Breast cancer dataset has 30 features in the order returned by
# sklearn.datasets.load_breast_cancer().
FEATURE_COUNT = 30


class PredictRequest(BaseModel):
    features: Annotated[list[float], Field(min_length=FEATURE_COUNT, max_length=FEATURE_COUNT)]

    model_config = {"json_schema_extra": {"examples": [{"features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]}]}}  # noqa: E501


class PredictResponse(BaseModel):
    prediction: int = Field(..., description="0=malignant, 1=benign")
    probability: float = Field(..., ge=0.0, le=1.0)
    class_name: str


class BatchPredictRequest(BaseModel):
    instances: Annotated[list[PredictRequest], Field(min_length=1, max_length=100)]


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str


class VersionResponse(BaseModel):
    model_version: str
    schema_version: str
    feature_count: int
