# model-serving-template: FastAPI + Docker

Inference service template. Trains a calibrated sklearn classifier on the Wisconsin breast cancer dataset and serves predictions via FastAPI. Multi-stage Docker build, Prometheus metrics, pytest suite.

## What it does

- Trains `CalibratedClassifierCV(RandomForestClassifier)` with 5-fold cross-validation
- Serves `/predict`, `/predict/batch`, `/healthz`, `/version` endpoints
- Exposes Prometheus metrics at `/metrics`
- Multi-stage Docker build; image under 500 MB
- Model loaded once at startup via lifespan context, not per request

**Test ROC-AUC: 0.9927** (80/20 stratified split, random_state=42)

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/predict` | Single prediction |
| POST | `/predict/batch` | Batch prediction (max 100 instances) |
| GET | `/healthz` | Liveness check |
| GET | `/version` | Model and schema version |
| GET | `/metrics` | Prometheus metrics |

## Run with Docker

```bash
docker build -t model-serving .
docker run -p 8000:8000 model-serving
```

## curl example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471,
                 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904,
                 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0,
                 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]
  }'
```

Response:

```json
{"prediction": 0, "probability": 0.9974, "class_name": "malignant"}
```

## Run locally

```bash
pip install -r requirements.txt
python training/train.py
uvicorn app.main:app --reload
```

## Test

```bash
pytest tests/ -v
```

If `model/model.joblib` is missing, `conftest.py` auto-trains before the suite runs.

## Input format

30 floats in the order returned by `sklearn.datasets.load_breast_cancer()`:
radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension — mean, standard error, and worst for each (10 groups of 3 = 30 features).

## Dataset

Wisconsin Diagnostic Breast Cancer (WDBC). 569 samples, 30 features, binary labels: 0=malignant, 1=benign.

## Project layout

```
app/
  main.py       FastAPI application, lifespan model loading
  model.py      inference logic (predict_single, predict_batch)
  schemas.py    Pydantic request/response models
training/
  train.py      training script — run once, saves model/model.joblib
tests/
  test_schemas.py     schema validation
  test_predict.py     endpoint integration tests
  test_regression.py  saved-model quality assertions
.github/workflows/ci.yml   build image + run tests on push
Dockerfile                 multi-stage build
```
