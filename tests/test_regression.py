"""Saved-model regression tests — assert the loaded artifact meets quality thresholds."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score

import joblib

MODEL_PATH = Path(__file__).parent.parent / "model" / "model.joblib"
AUC_THRESHOLD = 0.98


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def dataset():
    X, y = load_breast_cancer(return_X_y=True)
    return X, y


def test_model_roc_auc_on_full_dataset(model, dataset):
    """Model must score >= 0.98 ROC-AUC on the full labeled dataset."""
    X, y = dataset
    y_prob = model.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, y_prob)
    assert auc >= AUC_THRESHOLD, f"ROC-AUC {auc:.4f} below threshold {AUC_THRESHOLD}"


def test_predict_proba_sums_to_one(model, dataset):
    """predict_proba rows must sum to 1.0 within floating-point tolerance."""
    X, _ = dataset
    proba = model.predict_proba(X[:20])
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_output_shape(model, dataset):
    """predict_proba returns (n_samples, 2) for a batch."""
    X, _ = dataset
    proba = model.predict_proba(X[:10])
    assert proba.shape == (10, 2)


def test_classes(model):
    """Model must have exactly two classes: 0 and 1."""
    assert list(model.classes_) == [0, 1]


def test_prediction_values_are_valid(model, dataset):
    """All predictions must be 0 or 1."""
    X, _ = dataset
    preds = model.predict(X)
    assert set(preds.tolist()).issubset({0, 1})
