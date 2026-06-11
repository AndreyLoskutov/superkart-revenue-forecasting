from __future__ import annotations

import importlib
import runpy
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_app_imports_without_running_ui():
    """Importing the app module should not execute Streamlit UI or load artifacts."""
    pytest.importorskip("streamlit")
    module = importlib.import_module("app.streamlit_app")

    assert hasattr(module, "main")
    assert hasattr(module, "render_input_form")
    assert module.SAMPLE_INPUT["Store_Id"] == "OUT004"


def test_streamlit_app_file_entrypoint_imports_src_package():
    """Streamlit executes app/streamlit_app.py as a file, so src must remain importable."""
    pytest.importorskip("streamlit")
    module_globals = runpy.run_path(
        str(ROOT / "app" / "streamlit_app.py"),
        run_name="__streamlit_entrypoint_test__",
    )

    assert "main" in module_globals
    assert module_globals["SAMPLE_INPUT"]["Store_Id"] == "OUT004"


def test_batch_template_contains_required_input_columns():
    """The downloadable batch template should expose the exact app input schema."""
    pytest.importorskip("streamlit")
    module = importlib.import_module("app.streamlit_app")

    template = module.make_batch_template()

    assert list(template.columns) == list(module.INPUT_COLUMNS)
    assert template.iloc[0]["Store_Id"] == "OUT004"


def test_batch_prediction_marks_valid_and_invalid_rows():
    """Batch scoring should keep row-level validation errors instead of failing the run."""
    pytest.importorskip("streamlit")
    module = importlib.import_module("app.streamlit_app")

    class FakePreprocessor:
        def transform(self, rows):
            return rows

    class FakeModel:
        def predict(self, rows):
            return [1234.56 for _ in range(len(rows))]

    rows = pd.concat(
        [
            module.make_batch_template(),
            module.make_batch_template().assign(Store_Id="OUT010"),
        ],
        ignore_index=True,
    )

    result = module.predict_batch(rows, FakeModel(), FakePreprocessor())

    assert result.loc[0, "status"] == "ok"
    assert result.loc[0, "prediction"] == 1234.56
    assert result.loc[1, "status"] == "error"
    assert "Store_Id" in result.loc[1, "error"]
