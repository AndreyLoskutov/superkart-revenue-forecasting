"""
Model training script for SuperKart Revenue Forecasting.

Trains four models in sequence:
  1. Naive baseline (store-product mean)
  2. Linear Regression
  3. Random Forest
  4. XGBoost (with optional Optuna hyperparameter tuning)

Additionally trains two quantile XGBoost models (q10 / q90) for prediction intervals.

All experiments are logged to MLflow.  Artifacts are saved to models/.

Usage:
    python -m src.train --data data/raw/SuperKart.csv --out models/ [--tune]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import cross_val_score
from xgboost import XGBRegressor

from src.config import (
    DATA_FILE,
    METRICS_FILE,
    MLFLOW_EXPERIMENT_NAME,
    MODEL_PATH,
    MODEL_Q10_PATH,
    MODEL_Q90_PATH,
    MODELS_DIR,
    OPTUNA_N_TRIALS,
    PREPROCESSOR_PATH,
    RANDOM_SEED,
    REPORTS_DIR,
    XGBOOST_DEFAULT_PARAMS,
)
from src.preprocessing import prepare_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, MAPE, and R² for a set of predictions.

    MAPE is expressed as a percentage (e.g., 5.3 means 5.3%).
    It is only meaningful when y_true has no zero values - for revenue
    data this is always the case.

    Args:
        y_true: Ground-truth target values.
        y_pred: Model predictions.

    Returns:
        Dict with keys 'rmse', 'mae', 'mape', 'r2'.
    """
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "r2": float(r2_score(y_true, y_pred)),
    }


def compute_group_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    groups: pd.Series,
) -> dict[str, dict[str, float | int]]:
    """Compute regression metrics for each group label."""
    frame = pd.DataFrame(
        {
            "actual": y_true.to_numpy(),
            "predicted": np.asarray(y_pred),
            "group": groups.to_numpy(),
        }
    )

    grouped_metrics: dict[str, dict[str, float | int]] = {}
    for group_name, group_frame in frame.groupby("group", sort=True):
        metrics = compute_metrics(
            group_frame["actual"],
            group_frame["predicted"].to_numpy(),
        )
        grouped_metrics[str(group_name)] = {"rows": int(len(group_frame)), **metrics}

    return grouped_metrics


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------


def train_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Naive baseline: predict the mean of the training target for every row.

    This is the simplest possible benchmark.  Any useful model must beat it.

    Args:
        X_train: Training features (unused - baseline is statistic-only).
        y_train: Training labels.
        X_test: Test features (unused).
        y_test: Test labels.

    Returns:
        Metrics dict for the baseline on the test set.
    """
    mean_pred = y_train.mean()
    y_pred = np.full(len(y_test), mean_pred)
    metrics = compute_metrics(y_test, y_pred)
    logger.info("Baseline → RMSE=%.1f  MAE=%.1f  R²=%.3f", metrics["rmse"], metrics["mae"], metrics["r2"])
    return metrics


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------


def _xgb_objective(
    trial: optuna.Trial,
    X_train_t: np.ndarray,
    y_train: pd.Series,
) -> float:
    """Optuna objective: minimise 5-fold CV RMSE on training data only.

    The test set is never passed to this function - hyperparameters are selected
    purely from cross-validation on the training split to avoid test-set leakage.
    The reported test-set metrics (in train()) are computed exactly once after
    the best hyperparameters are chosen.

    Args:
        trial: Optuna trial object.
        X_train_t: Preprocessed training features (numpy array).
        y_train: Training labels.

    Returns:
        Mean 5-fold CV RMSE for this trial's hyperparameters.
    """
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbosity": 0,
    }
    model = XGBRegressor(**params)
    cv_scores = cross_val_score(
        model,
        X_train_t,
        y_train,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    return float(-cv_scores.mean())


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------


def train(data_path: Path, output_dir: Path, tune: bool = False) -> dict:
    """End-to-end training: load data → preprocess → train all models → save artifacts.

    Args:
        data_path: Path to the raw CSV file.
        output_dir: Directory where model artifacts will be saved.
        tune: If True, run Optuna hyperparameter search for XGBoost.

    Returns:
        Dict mapping model name → metrics dict (rmse, mae, r2).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Preprocess ---
    logger.info("Loading and preprocessing data from %s ...", data_path)
    X_train, X_test, y_train, y_test, pipeline = prepare_data(data_path)

    X_train_t = pipeline.transform(X_train)
    X_test_t = pipeline.transform(X_test)

    all_metrics: dict[str, dict] = {}

    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # -----------------------------------------------------------------------
    # 1. Naive baseline
    # -----------------------------------------------------------------------
    with mlflow.start_run(run_name="baseline"):
        m = train_baseline(X_train, y_train, X_test, y_test)
        mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})
        all_metrics["naive_baseline"] = m

    # -----------------------------------------------------------------------
    # 2. Linear Regression
    # -----------------------------------------------------------------------
    with mlflow.start_run(run_name="linear_regression"):
        logger.info("Training Linear Regression ...")
        lr = LinearRegression()
        lr.fit(X_train_t, y_train)
        m = compute_metrics(y_test, lr.predict(X_test_t))
        mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})
        logger.info("LinearRegression → RMSE=%.1f  MAE=%.1f  R²=%.3f", m["rmse"], m["mae"], m["r2"])
        all_metrics["linear_regression"] = m

    # -----------------------------------------------------------------------
    # 3. Random Forest
    # -----------------------------------------------------------------------
    with mlflow.start_run(run_name="random_forest"):
        logger.info("Training Random Forest ...")
        rf_params = {"n_estimators": 300, "max_depth": 10, "random_state": RANDOM_SEED, "n_jobs": -1}
        rf = RandomForestRegressor(**rf_params)
        rf.fit(X_train_t, y_train)
        m = compute_metrics(y_test, rf.predict(X_test_t))
        mlflow.log_params(rf_params)
        mlflow.log_metrics({f"test_{k}": v for k, v in m.items()})
        logger.info("RandomForest → RMSE=%.1f  MAE=%.1f  R²=%.3f", m["rmse"], m["mae"], m["r2"])
        all_metrics["random_forest"] = m

    # -----------------------------------------------------------------------
    # 4. XGBoost - default or Optuna-tuned
    # -----------------------------------------------------------------------
    with mlflow.start_run(run_name="xgboost_optuna" if tune else "xgboost_default"):
        if tune:
            logger.info("Running Optuna hyperparameter search (%d trials) ...", OPTUNA_N_TRIALS)
            t0 = time.time()
            # Seeded sampler ensures reproducible trial order across runs
            sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
            study = optuna.create_study(direction="minimize", sampler=sampler)
            study.optimize(
                lambda trial: _xgb_objective(trial, X_train_t, y_train),
                n_trials=OPTUNA_N_TRIALS,
                show_progress_bar=True,
            )
            best_params = {**study.best_params, "random_state": RANDOM_SEED, "n_jobs": -1, "verbosity": 0}
            logger.info("Optuna finished in %.1fs. Best CV-RMSE=%.1f", time.time() - t0, study.best_value)
        else:
            best_params = XGBOOST_DEFAULT_PARAMS

        xgb = XGBRegressor(**best_params)
        xgb.fit(X_train_t, y_train)
        y_pred = xgb.predict(X_test_t)
        point_metrics = compute_metrics(y_test, y_pred)
        store_metrics = compute_group_metrics(y_test, y_pred, X_test["Store_Id"])
        m = {**point_metrics, "by_store": store_metrics}
        mlflow.log_params(best_params)
        mlflow.log_metrics({f"test_{k}": v for k, v in point_metrics.items()})
        mlflow.sklearn.log_model(xgb, artifact_path="model")
        logger.info("XGBoost → RMSE=%.1f  MAE=%.1f  R²=%.3f", m["rmse"], m["mae"], m["r2"])
        all_metrics["xgboost"] = m

    # -----------------------------------------------------------------------
    # 5. Quantile models (q10, q90) for prediction intervals
    # -----------------------------------------------------------------------
    logger.info("Training quantile models (q10 / q90) for prediction intervals ...")
    for alpha, path in [(0.1, MODEL_Q10_PATH), (0.9, MODEL_Q90_PATH)]:
        with mlflow.start_run(run_name=f"xgboost_q{int(alpha * 100)}"):
            q_params = {
                **best_params,
                "objective": "reg:quantileerror",
                "quantile_alpha": alpha,
            }
            q_model = XGBRegressor(**q_params)
            q_model.fit(X_train_t, y_train)
            joblib.dump(q_model, path)
            mlflow.log_params({"quantile_alpha": alpha})
            logger.info("Saved quantile q%d model → %s", int(alpha * 100), path)

    # -----------------------------------------------------------------------
    # Save primary artifacts
    # -----------------------------------------------------------------------
    joblib.dump(xgb, MODEL_PATH)
    joblib.dump(pipeline, PREPROCESSOR_PATH)
    logger.info("Saved model → %s", MODEL_PATH)
    logger.info("Saved preprocessor → %s", PREPROCESSOR_PATH)

    # Save metrics JSON for model card and README
    with open(METRICS_FILE, "w") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info("Saved metrics → %s", METRICS_FILE)

    # Summary table
    print("\n" + "=" * 72)
    print(f"{'Model':<25} {'RMSE':>8} {'MAE':>8} {'MAPE%':>7} {'R²':>7}")
    print("-" * 72)
    for name, m in all_metrics.items():
        print(
            f"{name:<25} {m['rmse']:>8.1f} {m['mae']:>8.1f} "
            f"{m.get('mape', float('nan')):>7.1f} {m['r2']:>7.3f}"
        )
    print("=" * 72)

    return all_metrics


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SuperKart Revenue Forecasting models.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA_FILE,
        help="Path to the raw CSV file (default: data/raw/SuperKart.csv)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=MODELS_DIR,
        help="Directory to save model artifacts (default: models/)",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run Optuna hyperparameter search for XGBoost (adds ~5 min).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train(data_path=args.data, output_dir=args.out, tune=args.tune)
