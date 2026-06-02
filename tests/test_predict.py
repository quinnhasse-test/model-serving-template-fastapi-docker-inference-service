import pytest
from fastapi.testclient import TestClient

from app.main import app

# First sample from load_breast_cancer() — known malignant (class 0).
MALIGNANT_FEATURES = [
    17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
    1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
    25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189,
]


@pytest.fixture(scope="module")
def client():
    # 'with' triggers the lifespan context, loading the model at startup.
    with TestClient(app) as c:
        yield c


def test_healthz_ok(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_version_shape(client):
    r = client.get("/version")
    assert r.status_code == 200
    data = r.json()
    assert data["feature_count"] == 30
    assert "model_version" in data
    assert "schema_version" in data


def test_predict_valid_response_shape(client):
    r = client.post("/predict", json={"features": MALIGNANT_FEATURES})
    assert r.status_code == 200
    data = r.json()
    assert data["prediction"] in (0, 1)
    assert 0.0 <= data["probability"] <= 1.0
    assert data["class_name"] in ("malignant", "benign")


def test_predict_known_malignant(client):
    r = client.post("/predict", json={"features": MALIGNANT_FEATURES})
    assert r.status_code == 200
    assert r.json()["prediction"] == 0
    assert r.json()["class_name"] == "malignant"


def test_predict_wrong_feature_count_returns_422(client):
    r = client.post("/predict", json={"features": [0.0] * 10})
    assert r.status_code == 422


def test_predict_empty_features_returns_422(client):
    r = client.post("/predict", json={"features": []})
    assert r.status_code == 422


def test_predict_missing_body_returns_422(client):
    r = client.post("/predict", json={})
    assert r.status_code == 422


def test_batch_predict_single_instance(client):
    r = client.post(
        "/predict/batch",
        json={"instances": [{"features": MALIGNANT_FEATURES}]},
    )
    assert r.status_code == 200
    data = r.json()
    assert len(data["predictions"]) == 1
    assert data["predictions"][0]["prediction"] in (0, 1)


def test_batch_predict_multiple_instances(client):
    payload = {"instances": [{"features": MALIGNANT_FEATURES}] * 5}
    r = client.post("/predict/batch", json=payload)
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 5


def test_batch_predict_empty_instances_returns_422(client):
    r = client.post("/predict/batch", json={"instances": []})
    assert r.status_code == 422


def test_metrics_endpoint_exists(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert b"http_requests" in r.content or b"python_gc" in r.content
