"""Auto-train the model if the artifact is missing before any test runs."""

import subprocess
import sys
from pathlib import Path


def pytest_configure(config):  # noqa: ARG001
    model_path = Path(__file__).parent.parent / "model" / "model.joblib"
    if not model_path.exists():
        print("Model artifact not found — running training/train.py...")
        subprocess.run(
            [sys.executable, "training/train.py"],
            check=True,
        )
