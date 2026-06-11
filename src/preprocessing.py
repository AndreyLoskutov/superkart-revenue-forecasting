"""
Data loading, cleaning, feature engineering, and sklearn pipeline construction
for the SuperKart Revenue Forecasting project.

All decisions are documented inline so the notebook can import and call these
functions rather than repeating logic in multiple places.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_FEATURE_COLUMNS,
    DATASET_YEAR,
    DROP_COLUMNS,
    RANDOM_SEED,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    TEST_SIZE,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_data(path: Path | str) -> pd.DataFrame:
    """Load the SuperKart CSV and validate that required columns are present.

    Args:
        path: Path to the raw CSV file.

    Returns:
        Raw DataFrame, unchanged.

    Raises:
        FileNotFoundError: If the file does not exist at the given path.
        ValueError: If any required column is missing from the CSV.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found at {path}. "
            "Place SuperKart.csv inside data/raw/ and re-run."
        )

    df = pd.read_csv(path)
    logger.info("Loaded %d rows × %d columns from %s", len(df), df.shape[1], path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}. "
            f"Found: {df.columns.tolist()}"
        )

    return df


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic cleaning rules to the raw DataFrame.

    Cleaning decisions:
    - Product_Weight: 3–4% missing values are left as NaN here. They are
      imputed by the sklearn Pipeline (SimpleImputer, strategy='median')
      which is fitted on training data only - avoiding leakage from the test
      set into the imputed training values.
    - Product_Allocated_Area: records with value 0 are physically invalid
      (a product with zero shelf area cannot exist). Replaced with NaN so the
      same pipeline imputer handles them consistently.
    - Store_Size: ~30% missing. Filled with 'Unknown' (a separate category)
      rather than the mode, to avoid assuming anything about unlabelled stores.
      The model can learn 'Unknown' as its own signal.
    - Sugar content labels: normalised to canonical values ('Low Sugar',
      'Regular', 'No Sugar') - purely a string-mapping step, no statistics.
    - Product_Id is dropped (identifier, not predictive).

    Leakage note: All steps here are either deterministic string mappings,
    identifier drops, or NaN introductions - none use statistics from the data.
    Statistical operations (median imputation, scaling) are deferred to the
    sklearn Pipeline which is fitted on training data only.

    Args:
        df: Raw DataFrame from load_data().

    Returns:
        Cleaned DataFrame. Numeric NaN values remain for the pipeline to handle.
    """
    df = df.copy()

    # Drop identifier columns
    df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns], inplace=True)

    # --- Product_Allocated_Area: replace invalid zero values with NaN ---
    # A value of 0 means the shelf allocation was not recorded.
    # Imputation is handled downstream by the sklearn Pipeline.
    if "Product_Allocated_Area" in df.columns:
        zero_count = (df["Product_Allocated_Area"] == 0).sum()
        if zero_count > 0:
            logger.info(
                "Product_Allocated_Area: replacing %d zero values with NaN "
                "(imputed by pipeline on training data only).",
                zero_count,
            )
            df["Product_Allocated_Area"] = df["Product_Allocated_Area"].replace(0, np.nan)

    # --- Store_Size: fill missing with explicit 'Unknown' category ---
    if "Store_Size" in df.columns:
        df["Store_Size"] = df["Store_Size"].fillna("Unknown")

    # --- Normalise sugar content labels ---
    if "Product_Sugar_Content" in df.columns:
        mapping = {
            "LF": "Low Sugar",
            "low fat": "Low Sugar",
            "Low Fat": "Low Sugar",
            "reg": "Regular",
        }
        df["Product_Sugar_Content"] = df["Product_Sugar_Content"].replace(mapping)

    # Log remaining nulls (expected in Product_Weight, possibly Product_Allocated_Area)
    numeric_nulls = df[ALL_FEATURE_COLUMNS].isnull().sum()
    if numeric_nulls.any():
        logger.info(
            "NaN values remaining after cleaning (to be imputed by pipeline): %s",
            numeric_nulls[numeric_nulls > 0].to_dict(),
        )

    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features.

    Features added:
    - store_age: years since establishment (2013 − year, matching the dataset era).
      Older stores typically have higher volumes from brand recognition.
    - price_visibility_ratio: Product_MRP × Product_Allocated_Area.
      Captures the joint effect of price point and shelf presence.

    Args:
        df: Cleaned DataFrame from clean_data().

    Returns:
        DataFrame with additional engineered columns.
    """
    df = df.copy()

    # DATASET_YEAR is imported from src.config - single source of truth for both
    # preprocessing and inference (predict.py uses the same constant).
    if "Store_Establishment_Year" in df.columns:
        df["store_age"] = DATASET_YEAR - df["Store_Establishment_Year"]

    if "Product_MRP" in df.columns and "Product_Allocated_Area" in df.columns:
        df["price_visibility_ratio"] = df["Product_MRP"] * df["Product_Allocated_Area"]

    return df


# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------


def split_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into train and test sets.

    Leakage note:
    This split is a random row split.  Because the same store can appear in
    both train and test (with different products), there is a mild risk of
    store-level leakage.  A stricter approach would group-split by Store_Id.
    For this dataset size (~8,500 rows) and use case (portfolio demonstration),
    random split is acceptable and consistent with published benchmarks.
    The limitation is documented in the notebook and model card.

    Args:
        df: Cleaned (and optionally feature-engineered) DataFrame.
        target_col: Name of the target column.
        test_size: Fraction of data reserved for testing.
        random_state: Seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info(
        "Split: train=%d rows, test=%d rows (%.0f%%/%.0f%%)",
        len(X_train),
        len(X_test),
        100 * (1 - test_size),
        100 * test_size,
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Derive numeric and categorical column names from a DataFrame.

    Derived rather than hardcoded so engineered features (store_age,
    price_visibility_ratio) are automatically included.

    Args:
        df: Feature DataFrame (no target column).

    Returns:
        Tuple of (numeric_cols, categorical_cols).
    """
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    return numeric_cols, categorical_cols


def build_pipeline(df: pd.DataFrame) -> Pipeline:
    """Construct a scikit-learn Pipeline with ColumnTransformer.

    Numeric features:
      1. SimpleImputer(strategy='median') - handles NaN values (Product_Weight
         and any zero-replaced Product_Allocated_Area values). The median is
         computed on training data only when pipeline.fit() is called, so there
         is no leakage from test-set values.
      2. StandardScaler - zero mean, unit variance.

    Categorical features:
      OneHotEncoder with handle_unknown='ignore' so categories unseen during
      training (e.g. new stores) produce zero vectors rather than errors.

    Args:
        df: Feature DataFrame used to derive column names (must not contain
            the target column).

    Returns:
        Unfitted sklearn Pipeline ready for fit_transform / fit + transform.
    """
    numeric_cols, categorical_cols = get_feature_columns(df)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(steps=[("preprocessor", preprocessor)])
    return pipeline


# ---------------------------------------------------------------------------
# Convenience: full preprocessing in one call
# ---------------------------------------------------------------------------


def prepare_data(
    path: Path | str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Pipeline]:
    """Run the full preprocessing pipeline end-to-end.

    Convenience function used by src/train.py.  Steps:
    load → clean → engineer_features → split → build_pipeline (fit on train only).

    Leakage guarantee:
    - clean_data() applies only deterministic transformations (string mapping,
      NaN introduction). No statistics are computed on the data.
    - engineer_features() applies deterministic arithmetic transformations.
    - The train/test split happens before the pipeline is fitted.
    - build_pipeline() creates a pipeline whose SimpleImputer and StandardScaler
      are fitted exclusively on X_train. X_test is only ever transformed, never
      used for fitting.

    Args:
        path: Path to the raw CSV file.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, fitted_pipeline).
    """
    df = load_data(path)
    df = clean_data(df)
    df = engineer_features(df)

    X_train, X_test, y_train, y_test = split_data(df)

    # Pipeline fitted on training data only - test set never touches fit()
    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train)

    return X_train, X_test, y_train, y_test, pipeline
