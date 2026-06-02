"""Train a calibrated RandomForest on the Wisconsin breast cancer dataset and save it."""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

OUTPUT_DIR = Path(__file__).parent.parent / "model"
MODEL_PATH = OUTPUT_DIR / "model.joblib"
METRICS_PATH = OUTPUT_DIR / "metrics.json"

RANDOM_STATE = 42
N_ESTIMATORS = 100
CV_FOLDS = 5
TEST_SIZE = 0.2


def train() -> dict:
    """Train, evaluate, and save the model.

    Returns:
        dict with cv_mean_auc, cv_std_auc, test_auc.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    base = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)

    cv_scores = cross_val_score(base, X_train, y_train, cv=CV_FOLDS, scoring="roc_auc")
    print(f"CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    calibrated = CalibratedClassifierCV(base, cv=CV_FOLDS, method="sigmoid")
    calibrated.fit(X_train, y_train)

    y_prob = calibrated.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, y_prob)
    print(f"Test ROC-AUC: {test_auc:.4f}")

    joblib.dump(calibrated, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")

    metrics = {
        "cv_mean_auc": float(np.round(cv_scores.mean(), 6)),
        "cv_std_auc": float(np.round(cv_scores.std(), 6)),
        "test_auc": float(np.round(test_auc, 6)),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Saved metrics to {METRICS_PATH}")

    return metrics


if __name__ == "__main__":
    train()
