"""
Standalone Streamlit app for SuperKart revenue prediction.

Primary deployment target: Hugging Face Spaces with the Streamlit SDK.
The app loads saved model artifacts from relative repository paths, caches them,
and never trains at startup.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    PRODUCT_SUGAR_CONTENT_VALUES,
    PRODUCT_TYPE_VALUES,
    STORE_ID_VALUES,
    STORE_LOCATION_CITY_TYPE_VALUES,
    STORE_SIZE_VALUES,
    STORE_TYPE_VALUES,
)
from src.predict import PredictionInput, load_artifacts, predict  # noqa: E402

SAMPLE_INPUT = {
    "Product_Weight": 12.66,
    "Product_Sugar_Content": "Low Sugar",
    "Product_Allocated_Area": 0.027,
    "Product_Type": "Frozen Foods",
    "Product_MRP": 117.08,
    "Store_Id": "OUT004",
    "Store_Establishment_Year": 2009,
    "Store_Size": "Medium",
    "Store_Location_City_Type": "Tier 2",
    "Store_Type": "Supermarket Type2",
}
INPUT_COLUMNS = tuple(SAMPLE_INPUT.keys())
RESULT_COLUMNS = ("prediction", "prediction_q10", "prediction_q90", "status", "error")


@st.cache_resource(show_spinner=False)
def get_model_artifacts() -> tuple[Any, Any, Any, Any]:
    """Load saved model artifacts once per Streamlit process."""
    return load_artifacts()


def _select_index(options: tuple[str, ...], value: str) -> int:
    """Return the index for a known option, falling back to the first value."""
    return options.index(value) if value in options else 0


def render_input_form() -> dict[str, Any]:
    """Render the Streamlit controls and return a prediction payload."""
    st.subheader("Product and Store Details")
    st.caption("Sample inputs are pre-filled from a valid SuperKart store-product record.")

    col1, col2 = st.columns(2)

    with col1:
        product_weight = st.number_input(
            "Product weight (kg)",
            min_value=1.0,
            max_value=35.0,
            value=float(SAMPLE_INPUT["Product_Weight"]),
            step=0.1,
        )
        product_sugar_content = st.selectbox(
            "Sugar content",
            PRODUCT_SUGAR_CONTENT_VALUES,
            index=_select_index(
                PRODUCT_SUGAR_CONTENT_VALUES, str(SAMPLE_INPUT["Product_Sugar_Content"])
            ),
        )
        product_allocated_area = st.number_input(
            "Allocated shelf area",
            min_value=0.001,
            max_value=0.5,
            value=float(SAMPLE_INPUT["Product_Allocated_Area"]),
            format="%.4f",
        )
        product_type = st.selectbox(
            "Product type",
            PRODUCT_TYPE_VALUES,
            index=_select_index(PRODUCT_TYPE_VALUES, str(SAMPLE_INPUT["Product_Type"])),
        )
        product_mrp = st.number_input(
            "Product MRP (USD)",
            min_value=30.0,
            max_value=270.0,
            value=float(SAMPLE_INPUT["Product_MRP"]),
            step=1.0,
        )

    with col2:
        store_id = st.selectbox(
            "Store ID",
            STORE_ID_VALUES,
            index=_select_index(STORE_ID_VALUES, str(SAMPLE_INPUT["Store_Id"])),
        )
        store_establishment_year = st.slider(
            "Store established",
            min_value=1985,
            max_value=2010,
            value=int(SAMPLE_INPUT["Store_Establishment_Year"]),
        )
        store_size = st.selectbox(
            "Store size",
            STORE_SIZE_VALUES,
            index=_select_index(STORE_SIZE_VALUES, str(SAMPLE_INPUT["Store_Size"])),
        )
        store_location_city_type = st.selectbox(
            "Store location tier",
            STORE_LOCATION_CITY_TYPE_VALUES,
            index=_select_index(
                STORE_LOCATION_CITY_TYPE_VALUES,
                str(SAMPLE_INPUT["Store_Location_City_Type"]),
            ),
        )
        store_type = st.selectbox(
            "Store type",
            STORE_TYPE_VALUES,
            index=_select_index(STORE_TYPE_VALUES, str(SAMPLE_INPUT["Store_Type"])),
        )

    return {
        "Product_Weight": product_weight,
        "Product_Sugar_Content": product_sugar_content,
        "Product_Allocated_Area": product_allocated_area,
        "Product_Type": product_type,
        "Product_MRP": product_mrp,
        "Store_Id": store_id,
        "Store_Establishment_Year": store_establishment_year,
        "Store_Size": store_size,
        "Store_Location_City_Type": store_location_city_type,
        "Store_Type": store_type,
    }


def render_prediction(result: dict[str, float]) -> None:
    """Render a model prediction in business language."""
    prediction = float(result["prediction"])
    st.divider()
    st.subheader("Forecast Results")
    st.metric(label="Expected quarterly revenue", value=f"${prediction:,.2f}")

    if "prediction_q10" in result and "prediction_q90" in result:
        q10 = float(result["prediction_q10"])
        q90 = float(result["prediction_q90"])
        st.info(
            f"80% planning interval: ${q10:,.2f} - ${q90:,.2f}\n\n"
            "Use the upper bound as a conservative replenishment planning scenario, "
            "not as a guaranteed sales target."
        )

    st.caption(
        "Model note: XGBoost is selected for serving because this app includes q10/q90 "
        "interval estimates. Random Forest has slightly better point-estimate RMSE in the notebook."
    )


def make_batch_template() -> pd.DataFrame:
    """Return a one-row CSV template with the required input columns."""
    return pd.DataFrame([SAMPLE_INPUT], columns=INPUT_COLUMNS)


def _format_validation_errors(exc: ValidationError) -> str:
    """Convert Pydantic validation errors into a compact row-level message."""
    messages = []
    for error in exc.errors():
        field = ".".join(str(part) for part in error["loc"])
        messages.append(f"{field}: {error['msg']}")
    return "; ".join(messages)


def predict_batch(
    rows: pd.DataFrame,
    model,
    preprocessor,
    q10_model=None,
    q90_model=None,
) -> pd.DataFrame:
    """Score a batch of rows and keep validation errors in the output table."""
    missing_columns = [column for column in INPUT_COLUMNS if column not in rows.columns]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"Batch CSV is missing required columns: {missing}")

    results: list[dict[str, Any]] = []
    for row_number, (_, row) in enumerate(rows.iterrows(), start=1):
        payload = {column: row[column] for column in INPUT_COLUMNS}
        result_row: dict[str, Any] = {"row_number": row_number, **payload}

        try:
            validated = PredictionInput(**payload)
            prediction = predict(validated, model, preprocessor, q10_model, q90_model)
            result_row.update(prediction)
            result_row["status"] = "ok"
            result_row["error"] = ""
        except ValidationError as exc:
            result_row.update({column: None for column in RESULT_COLUMNS[:3]})
            result_row["status"] = "error"
            result_row["error"] = _format_validation_errors(exc)
        except Exception as exc:
            result_row.update({column: None for column in RESULT_COLUMNS[:3]})
            result_row["status"] = "error"
            result_row["error"] = str(exc)

        results.append(result_row)

    return pd.DataFrame(results)


def render_batch_form(model, preprocessor, q10_model=None, q90_model=None) -> None:
    """Render CSV batch scoring controls."""
    st.subheader("Batch Forecast")

    template_csv = make_batch_template().to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV template",
        data=template_csv,
        file_name="superkart_batch_template.csv",
        mime="text/csv",
        use_container_width=True,
    )

    uploaded_file = st.file_uploader("Upload batch CSV", type=["csv"])
    if uploaded_file is None:
        return

    try:
        batch_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error("Could not read CSV file.")
        st.code(str(exc))
        return

    st.dataframe(batch_df.head(25), use_container_width=True)

    if st.button("Forecast batch", type="primary", use_container_width=True):
        try:
            result_df = predict_batch(batch_df, model, preprocessor, q10_model, q90_model)
        except ValueError as exc:
            st.error(str(exc))
            return

        ok_count = int((result_df["status"] == "ok").sum())
        error_count = int((result_df["status"] == "error").sum())

        col1, col2 = st.columns(2)
        col1.metric("Rows scored", ok_count)
        col2.metric("Rows with errors", error_count)

        st.dataframe(result_df, use_container_width=True)
        st.download_button(
            "Download predictions",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name="superkart_batch_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )


def main() -> None:
    """Run the Streamlit app."""
    st.set_page_config(page_title="SuperKart Revenue Prediction", layout="centered")

    st.title("SuperKart Revenue Prediction")
    st.caption(
        "Estimate quarterly revenue for a known store-product pair using saved model artifacts."
    )

    try:
        model, preprocessor, q10_model, q90_model = get_model_artifacts()
    except FileNotFoundError as exc:
        st.error("Model artifacts were not found. Run training first or include models/ in deployment.")
        st.code(str(exc))
        st.stop()
    except Exception as exc:
        st.error("Model artifacts could not be loaded in this environment.")
        st.code(str(exc))
        st.stop()

    with st.sidebar:
        st.header("Model Status")
        st.success("Saved artifacts loaded")
        if q10_model is not None and q90_model is not None:
            st.info("Prediction intervals available")
        else:
            st.warning("Prediction interval artifacts are missing")
        st.caption("No training is performed by the app.")

    single_tab, batch_tab = st.tabs(["Single Forecast", "Batch Forecast"])

    with single_tab:
        payload = render_input_form()

        if st.button("Forecast revenue", type="primary", use_container_width=True):
            try:
                validated = PredictionInput(**payload)
                result = predict(validated, model, preprocessor, q10_model, q90_model)
            except ValidationError as exc:
                st.error("Input validation failed.")
                st.json(exc.errors())
                st.stop()
            except Exception as exc:
                st.error("Prediction failed. Check model artifacts and input schema.")
                st.code(str(exc))
                st.stop()

            render_prediction(result)

    with batch_tab:
        render_batch_form(model, preprocessor, q10_model, q90_model)

    st.divider()
    st.caption(
        "Local launch: streamlit run app/streamlit_app.py | "
        "Primary deployment target: Hugging Face Spaces with Streamlit"
    )


if __name__ == "__main__":
    main()
