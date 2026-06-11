"""
Shared pytest fixtures for SuperKart Revenue Forecasting tests.

Fixtures here are available to all test files automatically.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import MODEL_PATH, PREPROCESSOR_PATH

# ---------------------------------------------------------------------------
# Dataset fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Return a small but schema-valid DataFrame mimicking the raw CSV.

    Ten rows with all required columns and realistic value ranges.
    Used by preprocessing tests that must not touch the real data file.
    """
    return pd.DataFrame(
        {
            "Product_Id": [f"FD{1000 + i:04d}" for i in range(10)],
            "Product_Weight": [12.0, None, 8.5, 15.3, 10.0, None, 7.8, 20.1, 14.5, 9.9],
            "Product_Sugar_Content": [
                "Low Sugar", "Regular", "No Sugar", "LF", "low fat",
                "Regular", "Low Sugar", "Regular", "No Sugar", "LF",
            ],
            "Product_Allocated_Area": [0.027, 0.05, 0.1, 0.08, 0.03,
                                       0.07, 0.12, 0.04, 0.09, 0.06],
            "Product_Type": [
                "Frozen Foods", "Dairy", "Canned", "Snack Foods", "Household",
                "Baking Goods", "Dairy", "Frozen Foods", "Canned", "Snack Foods",
            ],
            "Product_MRP": [117.08, 171.43, 162.08, 186.31, 90.5,
                            140.0, 200.0, 75.0, 130.5, 160.0],
            "Store_Id": [f"OUT{str(i + 1).zfill(3)}" for i in range(10)],
            "Store_Establishment_Year": [2009, 1999, 1987, 2003, 2010,
                                         1995, 2001, 2008, 1992, 2005],
            "Store_Size": ["Medium", None, "High", "Small", "Medium",
                           "High", None, "Small", "Medium", "High"],
            "Store_Location_City_Type": [
                "Tier 2", "Tier 1", "Tier 2", "Tier 3", "Tier 1",
                "Tier 3", "Tier 2", "Tier 1", "Tier 3", "Tier 2",
            ],
            "Store_Type": [
                "Supermarket Type2", "Departmental Store", "Supermarket Type1",
                "Food Mart", "Supermarket Type1", "Supermarket Type2",
                "Departmental Store", "Food Mart", "Supermarket Type1", "Supermarket Type2",
            ],
            "Product_Store_Sales_Total": [
                2842.4, 4830.0, 4130.2, 3100.0, 1500.0,
                3800.0, 5200.0, 980.0, 2700.0, 3450.0,
            ],
        }
    )


@pytest.fixture
def sample_clean_df(sample_raw_df) -> pd.DataFrame:
    """Return a cleaned version of sample_raw_df."""
    from src.preprocessing import clean_data, engineer_features
    return engineer_features(clean_data(sample_raw_df))


# ---------------------------------------------------------------------------
# Model artifact fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def trained_artifacts():
    """Load model + preprocessor from disk if they exist; skip otherwise.

    Tests that require trained models are skipped in CI until `make train`
    has been run.  This is the expected behaviour: training is not part of CI
    (it takes too long), but inference tests run once artifacts are present.
    """
    if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
        pytest.skip(
            "Trained artifacts not found. Run `make train` to generate them before "
            "running inference tests."
        )
    from src.predict import load_artifacts
    return load_artifacts()
