"""
Inference module for SuperKart Revenue Prediction.

Provides:
  - PredictionInput: Pydantic schema for input validation.
  - load_artifacts(): cached model + preprocessor loading from relative paths.
  - predict(): single-record inference with optional prediction intervals.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from src.config import (
    DATASET_YEAR,
    MODEL_PATH,
    MODEL_Q10_PATH,
    MODEL_Q90_PATH,
    PREPROCESSOR_PATH,
    PRODUCT_SUGAR_CONTENT_VALUES,
    PRODUCT_TYPE_VALUES,
    STORE_ID_VALUES,
    STORE_LOCATION_CITY_TYPE_VALUES,
    STORE_SIZE_VALUES,
    STORE_TYPE_VALUES,
)

logger = logging.getLogger(__name__)

CATEGORY_OPTIONS = {
    "Product_Sugar_Content": PRODUCT_SUGAR_CONTENT_VALUES,
    "Product_Type": PRODUCT_TYPE_VALUES,
    "Store_Id": STORE_ID_VALUES,
    "Store_Size": STORE_SIZE_VALUES,
    "Store_Location_City_Type": STORE_LOCATION_CITY_TYPE_VALUES,
    "Store_Type": STORE_TYPE_VALUES,
}


class PredictionInput(BaseModel):
    """Input schema for a single store-product revenue prediction."""

    Product_Weight: float = Field(
        ..., ge=1.0, le=35.0, description="Product weight in kg (1.0-35.0)"
    )
    Product_Sugar_Content: str = Field(
        ..., description="Sugar content category: Low Sugar, Regular, or No Sugar"
    )
    Product_Allocated_Area: float = Field(
        ..., ge=0.001, le=0.5, description="Fraction of total shelf area allocated (0.001-0.5)"
    )
    Product_Type: str = Field(..., description="Product category present in the training data")
    Product_MRP: float = Field(
        ..., ge=30.0, le=270.0, description="Maximum Retail Price in USD (30-270)"
    )
    Store_Id: str = Field(..., description="Store identifier present in the training data")
    Store_Establishment_Year: int = Field(
        ..., ge=1985, le=2010, description="Year the store was established (1985-2010)"
    )
    Store_Size: str = Field(..., description="Store size category")
    Store_Location_City_Type: str = Field(..., description="City tier of store location")
    Store_Type: str = Field(..., description="Store format")

    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }

    @field_validator(*CATEGORY_OPTIONS.keys())
    @classmethod
    def validate_category(cls, value: str, info):
        """Reject unsupported categories instead of silently zero-encoding them."""
        allowed = CATEGORY_OPTIONS[info.field_name]
        if value not in allowed:
            allowed_text = ", ".join(allowed)
            raise ValueError(f"{info.field_name} must be one of: {allowed_text}")
        return value


@lru_cache(maxsize=1)
def load_artifacts(
    model_path: Path = MODEL_PATH,
    preprocessor_path: Path = PREPROCESSOR_PATH,
    q10_path: Path | None = MODEL_Q10_PATH,
    q90_path: Path | None = MODEL_Q90_PATH,
) -> tuple:
    """Load model and preprocessing pipeline from disk.

    The default paths are relative to the repository root via src.config. Results
    are cached so API startup and repeated smoke tests do not reload joblib files.
    """
    for path in (model_path, preprocessor_path):
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Artifact not found: {path}\n"
                "Run `make train` or `python -m src.train` to generate model files."
            )

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    logger.info("Loaded model from %s", model_path)
    logger.info("Loaded preprocessor from %s", preprocessor_path)

    q10 = joblib.load(q10_path) if q10_path and Path(q10_path).exists() else None
    q90 = joblib.load(q90_path) if q90_path and Path(q90_path).exists() else None

    if q10 is None or q90 is None:
        logger.warning("Quantile models not found; prediction intervals will be unavailable.")

    return model, preprocessor, q10, q90


def _input_to_dataframe(data: PredictionInput) -> pd.DataFrame:
    """Convert a PredictionInput into a single-row DataFrame for the pipeline."""
    row = data.model_dump()
    row["store_age"] = DATASET_YEAR - row["Store_Establishment_Year"]
    row["price_visibility_ratio"] = row["Product_MRP"] * row["Product_Allocated_Area"]
    return pd.DataFrame([row])


def predict(
    data: PredictionInput,
    model,
    preprocessor,
    q10_model=None,
    q90_model=None,
) -> dict[str, float]:
    """Run inference for a single store-product pair."""
    df = _input_to_dataframe(data)
    X_t = preprocessor.transform(df)

    point = float(model.predict(X_t)[0])
    result: dict[str, float] = {"prediction": round(point, 2)}

    if q10_model is not None and q90_model is not None:
        q10 = float(q10_model.predict(X_t)[0])
        q90 = float(q90_model.predict(X_t)[0])

        # Quantile crossing can occur when quantile models are fit separately.
        if q10 > q90:
            logger.warning("Quantile crossing detected (q10=%.2f > q90=%.2f); clamping.", q10, q90)
            q10, q90 = min(q10, q90), max(q10, q90)
        q10 = min(q10, point)
        q90 = max(q90, point)

        result["prediction_q10"] = round(q10, 2)
        result["prediction_q90"] = round(q90, 2)

    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    model, preprocessor, q10, q90 = load_artifacts()

    sample = PredictionInput(
        Product_Weight=12.66,
        Product_Sugar_Content="Low Sugar",
        Product_Allocated_Area=0.027,
        Product_Type="Frozen Foods",
        Product_MRP=117.08,
        Store_Id="OUT004",
        Store_Establishment_Year=2009,
        Store_Size="Medium",
        Store_Location_City_Type="Tier 2",
        Store_Type="Supermarket Type2",
    )

    print("Sample prediction:", predict(sample, model, preprocessor, q10, q90))
