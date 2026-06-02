"""Model loading and inference. The model is loaded once at module import time."""

from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path(__file__).parent.parent / "model" / "model.joblib"
CLASSES = ["malignant", "benign"]

# Loaded once at startup via load_model(); not per-request.
_model = None


def load_model() -> None:
    """Load the model artifact into memory. Call once at application startup."""
    global _model
    _model = joblib.load(MODEL_PATH)


def get_model():
    """Return the in-memory model, raising if load_model() has not been called."""
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() at startup.")
    return _model


def predict_single(features: list[float]) -> dict:
    """Run inference on one sample.

    Args:
        features: 30 floats in sklearn breast-cancer dataset order.

    Returns:
        dict with keys prediction (int), probability (float), class_name (str).
    """
    model = get_model()
    X = np.array(features, dtype=np.float64).reshape(1, -1)
    pred = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0][pred])
    return {
        "prediction": pred,
        "probability": prob,
        "class_name": CLASSES[pred],
    }


def predict_batch(instances: list[list[float]]) -> list[dict]:
    """Run inference on a batch of samples.

    Args:
        instances: list of feature vectors, each with 30 floats.

    Returns:
        list of dicts with keys prediction, probability, class_name.
    """
    model = get_model()
    X = np.array(instances, dtype=np.float64)
    preds = model.predict(X).tolist()
    proba = model.predict_proba(X)
    results = []
    for i, pred in enumerate(preds):
        pred = int(pred)
        results.append(
            {
                "prediction": pred,
                "probability": float(proba[i][pred]),
                "class_name": CLASSES[pred],
            }
        )
    return results
