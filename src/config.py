"""
Central configuration for SuperKart Revenue Forecasting.

All modules import paths and parameters from here.
No hardcoded paths or constants anywhere else in src/.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DATA_FILE = RAW_DATA_DIR / "SuperKart.csv"

MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "superkart_xgb_v1.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"

# Quantile models for prediction intervals
MODEL_Q10_PATH = MODELS_DIR / "superkart_xgb_q10.joblib"
MODEL_Q90_PATH = MODELS_DIR / "superkart_xgb_q90.joblib"

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_FILE = REPORTS_DIR / "metrics.json"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
# Reference year used to compute store_age = DATASET_YEAR - Store_Establishment_Year.
# Matches the dataset collection era (BigMart / SuperKart data is from 2013).
# Centralised here so preprocessing.py and predict.py stay in sync.
DATASET_YEAR = 2013

# ---------------------------------------------------------------------------
# Dataset columns
# ---------------------------------------------------------------------------
TARGET_COLUMN = "Product_Store_Sales_Total"

# Columns to drop before modelling (identifiers, not predictive)
DROP_COLUMNS = ["Product_Id"]

NUMERIC_FEATURES = [
    "Product_Weight",
    "Product_Allocated_Area",
    "Product_MRP",
    "Store_Establishment_Year",
]

CATEGORICAL_FEATURES = [
    "Product_Sugar_Content",
    "Product_Type",
    "Store_Id",
    "Store_Size",
    "Store_Location_City_Type",
    "Store_Type",
]

ALL_FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Required columns in the raw CSV (used for validation)
REQUIRED_COLUMNS = ALL_FEATURE_COLUMNS + [TARGET_COLUMN]

# ---------------------------------------------------------------------------
# Inference category options
# ---------------------------------------------------------------------------
# These values reflect the categories present in the current SuperKart CSV and
# are shared by the API schema validation and Streamlit UI. OneHotEncoder still
# uses handle_unknown='ignore', but rejecting invalid public inputs avoids silent
# all-zero encodings for typos or unsupported stores.
PRODUCT_SUGAR_CONTENT_VALUES = ("Low Sugar", "Regular", "No Sugar")

PRODUCT_TYPE_VALUES = (
    "Baking Goods",
    "Breads",
    "Breakfast",
    "Canned",
    "Dairy",
    "Frozen Foods",
    "Fruits and Vegetables",
    "Hard Drinks",
    "Health and Hygiene",
    "Household",
    "Meat",
    "Others",
    "Seafood",
    "Snack Foods",
    "Soft Drinks",
    "Starchy Foods",
)

STORE_ID_VALUES = ("OUT001", "OUT002", "OUT003", "OUT004")
STORE_SIZE_VALUES = ("Small", "Medium", "High", "Unknown")
STORE_LOCATION_CITY_TYPE_VALUES = ("Tier 1", "Tier 2", "Tier 3")
STORE_TYPE_VALUES = (
    "Departmental Store",
    "Food Mart",
    "Supermarket Type1",
    "Supermarket Type2",
)

# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
TEST_SIZE = 0.2

# ---------------------------------------------------------------------------
# XGBoost default hyperparameters (used when Optuna is not run)
# ---------------------------------------------------------------------------
XGBOOST_DEFAULT_PARAMS: dict = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

# ---------------------------------------------------------------------------
# Optuna
# ---------------------------------------------------------------------------
OPTUNA_N_TRIALS = 50
OPTUNA_STUDY_NAME = "superkart-xgb"

# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
MLFLOW_EXPERIMENT_NAME = "superkart-revenue-forecasting"
