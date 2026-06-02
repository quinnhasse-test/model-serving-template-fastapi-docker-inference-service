import pytest
from pydantic import ValidationError

from app.schemas import BatchPredictRequest, PredictRequest

VALID_FEATURES = [0.0] * 30


def test_predict_request_valid():
    req = PredictRequest(features=VALID_FEATURES)
    assert len(req.features) == 30


def test_predict_request_too_few_features():
    with pytest.raises(ValidationError):
        PredictRequest(features=[0.0] * 29)


def test_predict_request_too_many_features():
    with pytest.raises(ValidationError):
        PredictRequest(features=[0.0] * 31)


def test_predict_request_non_numeric_rejected():
    with pytest.raises(ValidationError):
        PredictRequest(features=["a"] * 30)


def test_batch_request_valid():
    req = BatchPredictRequest(instances=[{"features": VALID_FEATURES}])
    assert len(req.instances) == 1


def test_batch_request_empty_rejected():
    with pytest.raises(ValidationError):
        BatchPredictRequest(instances=[])


def test_batch_request_over_limit_rejected():
    with pytest.raises(ValidationError):
        BatchPredictRequest(instances=[{"features": VALID_FEATURES}] * 101)


def test_batch_request_at_limit():
    req = BatchPredictRequest(instances=[{"features": VALID_FEATURES}] * 100)
    assert len(req.instances) == 100
