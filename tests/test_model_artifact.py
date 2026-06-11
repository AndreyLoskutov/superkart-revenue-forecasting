from __future__ import annotations

import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT / "models" / "model_metadata.json"


def test_model_metadata_and_artifacts_exist():
    """The serving metadata and referenced model artifacts must be present."""
    assert METADATA_PATH.exists(), "Missing models/model_metadata.json"

    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    artifact_paths = [
        metadata["selected_serving_model"],
        metadata["preprocessor"],
        metadata["interval_models"]["q10"],
        metadata["interval_models"]["q90"],
    ]

    for artifact_path in artifact_paths:
        path = ROOT / artifact_path
        assert path.exists(), f"Missing model artifact: {artifact_path}"
        assert path.stat().st_size > 0, f"Empty model artifact: {artifact_path}"


def test_model_artifact_interfaces_loadable():
    """Saved serving artifacts should load and expose expected inference methods."""
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    model = joblib.load(ROOT / metadata["selected_serving_model"])
    preprocessor = joblib.load(ROOT / metadata["preprocessor"])
    q10_model = joblib.load(ROOT / metadata["interval_models"]["q10"])
    q90_model = joblib.load(ROOT / metadata["interval_models"]["q90"])

    assert callable(getattr(model, "predict", None))
    assert callable(getattr(preprocessor, "transform", None))
    assert callable(getattr(q10_model, "predict", None))
    assert callable(getattr(q90_model, "predict", None))
