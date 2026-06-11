"""
Unit tests for src/preprocessing.py.

These tests run with no model files and no real CSV - only the
sample_raw_df fixture from conftest.py.  They verify that data
cleaning, feature engineering, and pipeline construction behave
correctly on a controlled small dataset.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import REQUIRED_COLUMNS, TARGET_COLUMN
from src.preprocessing import (
    build_pipeline,
    clean_data,
    load_data,
    split_data,
)

# ---------------------------------------------------------------------------
# load_data
# ---------------------------------------------------------------------------


def test_load_data_raises_if_file_missing(tmp_path):
    """load_data must raise FileNotFoundError for a non-existent path."""
    with pytest.raises(FileNotFoundError, match="not found"):
        load_data(tmp_path / "nonexistent.csv")


def test_load_data_raises_on_missing_columns(tmp_path):
    """load_data must raise ValueError when required columns are absent."""
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("col_a,col_b\n1,2\n3,4\n")
    with pytest.raises(ValueError, match="missing required columns"):
        load_data(bad_csv)


def test_load_data_succeeds_with_valid_csv(tmp_path, sample_raw_df):
    """load_data returns a DataFrame with the expected columns when the CSV is valid."""
    path = tmp_path / "valid.csv"
    sample_raw_df.to_csv(path, index=False)
    df = load_data(path)
    assert isinstance(df, pd.DataFrame)
    for col in REQUIRED_COLUMNS:
        assert col in df.columns


# ---------------------------------------------------------------------------
# clean_data
# ---------------------------------------------------------------------------


def test_clean_data_leaves_weight_nulls_for_pipeline(sample_raw_df):
    """clean_data() must NOT impute Product_Weight - that is the pipeline's job.

    Imputation is deliberately deferred to the sklearn Pipeline so that median
    values are computed on training data only.  If clean_data() were to impute
    using the full dataset, test-set statistics would leak into the training
    medians.
    """
    assert sample_raw_df["Product_Weight"].isnull().any(), "Fixture should have nulls"
    cleaned = clean_data(sample_raw_df)
    # NaN values must still be present - pipeline will handle them
    assert cleaned["Product_Weight"].isnull().sum() > 0, (
        "clean_data() should not impute Product_Weight; pipeline handles this."
    )


def test_clean_data_fills_store_size_nulls(sample_raw_df):
    """After cleaning, Store_Size must have no null values (filled with 'Unknown')."""
    assert sample_raw_df["Store_Size"].isnull().any(), "Fixture should have nulls"
    cleaned = clean_data(sample_raw_df)
    assert cleaned["Store_Size"].isnull().sum() == 0
    assert (cleaned["Store_Size"] == "Unknown").any()


def test_clean_data_normalises_sugar_content(sample_raw_df):
    """Sugar content aliases ('LF', 'low fat') are mapped to standard values."""
    cleaned = clean_data(sample_raw_df)
    valid_values = {"Low Sugar", "Regular", "No Sugar"}
    assert set(cleaned["Product_Sugar_Content"].unique()).issubset(valid_values)


def test_clean_data_drops_product_id(sample_raw_df):
    """Product_Id (identifier column) must be removed after cleaning."""
    assert "Product_Id" in sample_raw_df.columns
    cleaned = clean_data(sample_raw_df)
    assert "Product_Id" not in cleaned.columns


# ---------------------------------------------------------------------------
# engineer_features
# ---------------------------------------------------------------------------


def test_engineer_features_creates_store_age(sample_clean_df):
    """engineer_features must add a 'store_age' column."""
    assert "store_age" in sample_clean_df.columns
    assert (sample_clean_df["store_age"] >= 0).all()


def test_engineer_features_creates_price_visibility(sample_clean_df):
    """engineer_features must add a 'price_visibility_ratio' column."""
    assert "price_visibility_ratio" in sample_clean_df.columns
    assert (sample_clean_df["price_visibility_ratio"] > 0).all()


# ---------------------------------------------------------------------------
# split_data
# ---------------------------------------------------------------------------


def test_split_data_proportions(sample_clean_df):
    """Train split should contain ~80% of rows, test ~20%."""
    n = len(sample_clean_df)
    X_train, X_test, y_train, y_test = split_data(sample_clean_df, test_size=0.2)
    assert len(X_train) + len(X_test) == n
    # Allow ±1 row tolerance for small datasets
    assert abs(len(X_test) / n - 0.2) < 0.15


def test_split_data_no_target_in_features(sample_clean_df):
    """Target column must not appear in X_train or X_test."""
    X_train, X_test, _, _ = split_data(sample_clean_df)
    assert TARGET_COLUMN not in X_train.columns
    assert TARGET_COLUMN not in X_test.columns


def test_split_data_no_overlap(sample_clean_df):
    """Train and test index sets must be disjoint."""
    X_train, X_test, _, _ = split_data(sample_clean_df)
    assert len(set(X_train.index) & set(X_test.index)) == 0


# ---------------------------------------------------------------------------
# build_pipeline
# ---------------------------------------------------------------------------


def test_pipeline_fit_transform_shape(sample_clean_df):
    """Pipeline output should have more columns than input due to OHE expansion."""
    X = sample_clean_df.drop(columns=[TARGET_COLUMN])
    pipeline = build_pipeline(X)
    X_t = pipeline.fit_transform(X)
    assert X_t.shape[0] == len(X)
    assert X_t.shape[1] > X.shape[1]  # OHE expands categorical columns


def test_pipeline_imputes_missing_weight(sample_clean_df):
    """Pipeline must produce no NaN values even when Product_Weight has nulls.

    This verifies the leakage-safe design: NaN values survive clean_data() and
    are imputed by SimpleImputer inside the pipeline (fit on training data only).
    """
    import numpy as np
    X = sample_clean_df.drop(columns=[TARGET_COLUMN])
    # Confirm NaN values are present before fit_transform
    assert X["Product_Weight"].isnull().any(), "Fixture should have NaN Product_Weight"
    pipeline = build_pipeline(X)
    X_t = pipeline.fit_transform(X)
    assert not np.isnan(X_t).any(), "Pipeline output must contain no NaN values"


def test_pipeline_handles_unknown_categories(sample_clean_df):
    """Pipeline with handle_unknown='ignore' must not raise on unseen categories."""
    X = sample_clean_df.drop(columns=[TARGET_COLUMN])
    pipeline = build_pipeline(X)
    pipeline.fit(X)

    # Introduce an unseen category
    X_new = X.copy().iloc[[0]]
    X_new["Product_Type"] = "UNSEEN_CATEGORY_XYZ"

    # Should not raise
    X_t = pipeline.transform(X_new)
    assert X_t.shape[0] == 1
