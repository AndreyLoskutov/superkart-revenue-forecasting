from __future__ import annotations

import importlib

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "fastapi",
        "httpx",
        "joblib",
        "mlflow",
        "numpy",
        "optuna",
        "pandas",
        "pydantic",
        "seaborn",
        "shap",
        "sklearn",
        "streamlit",
        "uvicorn",
        "xgboost",
    ],
)
def test_critical_requirement_imports(module_name):
    """Critical runtime, training, and notebook packages should import."""
    assert importlib.import_module(module_name)
