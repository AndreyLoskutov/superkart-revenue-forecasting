# SuperKart Revenue Prediction

[![CI](https://github.com/andreyloskutov/superkart-revenue-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/andreyloskutov/superkart-revenue-forecasting/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Project Type](https://img.shields.io/badge/Project-Business%20ML%20Regression-purple.svg)](#business-problem)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.x-orange.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Local%20Verified-FF4B4B.svg)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Streamlit%20image-2496ED.svg)](Dockerfile)
[![Hugging Face Spaces](https://img.shields.io/badge/Hugging%20Face-Space-yellow.svg)](https://huggingface.co/spaces/andreyloskutov/superkart-revenue-prediction)
[![Deployment](https://img.shields.io/badge/Deployment-Verified%202026--06--11-brightgreen.svg)](https://andreyloskutov-superkart-revenue-prediction.hf.space)
[![Tests](https://img.shields.io/badge/Tests-pytest-blueviolet.svg)](tests/)

**Author:** Andrey Loskutov  
**Portfolio Project:** Retail revenue prediction with tabular ML, uncertainty intervals, and Streamlit deployment  
**Target Roles:** Data Scientist | Machine Learning Engineer | Analytics Engineer  
**Live Demo:** [Hugging Face Space](https://huggingface.co/spaces/andreyloskutov/superkart-revenue-prediction)

Predict quarterly store-product revenue for a retail chain so category, procurement, and operations teams can prioritize inventory and shelf-space decisions with a reproducible tabular ML pipeline.

This project is a **business ML regression project** in a 5-project US-market data science portfolio. It is distinct from the churn, hotel cancellation, medical RAG, and A/B testing projects because it focuses on retail revenue prediction, model uncertainty, explainability, and API/UI deployment patterns.

## Hiring Manager Snapshot

| Signal | Evidence in this project |
|---|---|
| Business framing | Clear retail planning use case, target definition, recommendations, and limitations. |
| End-to-end ML | EDA, feature engineering, train/test split, preprocessing pipeline, model comparison, tuned XGBoost, and prediction intervals. |
| Product delivery | Streamlit app for single and batch scoring, FastAPI prediction endpoint, Dockerfile, and Hugging Face deployment target. |
| Model judgment | Documents why XGBoost is served even though Random Forest has a slightly lower point-estimate RMSE. |
| Recruiter-friendly proof | Metrics, screenshots, diagnostics, SHAP explanations, tests, CI, and reproducible commands are all linked from the README. |

## Key Results

Metrics below are traceable to `reports/metrics.json` and the executed outputs in `notebooks/01_eda_modeling.ipynb`.

| Result | Value | Trace |
|---|---:|---|
| Verified dataset shape | 8,763 rows x 12 raw columns | Notebook executed cell 7; local CSV schema from the audit |
| Target | `Product_Store_Sales_Total` | `src/config.py`, notebook cells 1 and 5 |
| Holdout split | 80/20 random row split, seed 42 | Notebook cell 21; `src/config.py` |
| Final selected serving model | XGBoost regressor | `models/superkart_xgb_v1.joblib`, `src/train.py` |
| Final model RMSE | $281.04 | `reports/metrics.json` |
| Final model MAPE | 4.23% | `reports/metrics.json` |
| RMSE reduction vs naive baseline | 73.7% | Notebook cell 29 |
| Prediction interval coverage | 85.7% on held-out rows | Notebook cell 35 |

Note: the original audit found older notebook text that mentioned 8,523 rows and missing values. The corrected notebook narrative, executed notebook output, and local CSV schema use 8,763 rows, 12 raw columns, and no missing values in the current data file.

## Model Comparison

Test set results use the 20% holdout split with `random_state=42`.

| Model | RMSE ($) | MAE ($) | MAPE (%) | R2 |
|---|---:|---:|---:|---:|
| Naive baseline, training mean | 1,068.19 | 840.79 | 33.63 | -0.0000 |
| Linear Regression | 435.33 | 256.88 | 9.60 | 0.8339 |
| Random Forest | **278.74** | **113.31** | **4.02** | **0.9319** |
| XGBoost, selected serving model | 281.04 | 115.28 | 4.23 | 0.9308 |

Random Forest has the best point-estimate RMSE on this split. XGBoost is selected for serving because the project also trains q10 and q90 XGBoost quantile models for prediction intervals, using the same serving pattern as the point model. The $2.30 RMSE difference is small, but the tradeoff is documented instead of hidden.

The headline R2 is a random-row holdout score across four known stores, not a new-store generalization score. When training is rerun, `src.train` writes XGBoost diagnostics grouped by `Store_Id` under `reports/metrics.json -> xgboost.by_store` so the blended score can be reviewed store by store. The raw CSV is intentionally excluded from this public checkout, so this cleanup does not claim freshly regenerated per-store numbers.

## Demo and App

Live demo: [Hugging Face Space](https://huggingface.co/spaces/andreyloskutov/superkart-revenue-prediction).
The Hugging Face page and Streamlit health endpoint were manually checked on June 11, 2026.

Primary app framework: **Streamlit**.

Primary deployment target: **Hugging Face Spaces with Streamlit**.

Local launch command:

```bash
streamlit run app/streamlit_app.py
```

Streamlit UI: `http://localhost:8501`

Public app URL: `https://andreyloskutov-superkart-revenue-prediction.hf.space`

The Streamlit app loads the saved model artifacts from `models/`, validates inputs with the project inference schema, and displays a point forecast plus q10/q90 interval. It does not train or tune models at startup.

## Visual Evidence

The repository includes committed screenshots and plots so reviewers can verify both the deployed product surface and the modeling work without rerunning the notebook.

### Product Demo Screenshots

| Streamlit single forecast | Streamlit batch forecast |
|---|---|
| <img src="screenshots/streamlit_single_prediction.png" width="360" alt="Streamlit single forecast screen showing product and store inputs, expected revenue, and planning interval"> | <img src="screenshots/streamlit_batch_prediction.png" width="520" alt="Streamlit batch forecast screen showing uploaded CSV rows, prediction columns, and row status"> |
| **What it shows:** the app validates one store-product record, returns an expected quarterly revenue forecast, and exposes the q10/q90 planning interval for business decision support. | **What it shows:** the app supports CSV batch scoring, reports rows scored and row-level errors, displays predictions with intervals, and provides a downloadable prediction output. |

| FastAPI OpenAPI docs |
|---|
| <img src="screenshots/fastapi_docs.png" width="620" alt="FastAPI Swagger UI showing health and predict endpoints plus request schemas"> |
| **What it shows:** the model is not only a notebook artifact; it has an API contract with `/health` and `/predict` endpoints for integration review. |

### Model Performance Diagnostics

| Holdout fit and residuals | Test-set diagnostic panel |
|---|---|
| <img src="reports/figures/predicted_vs_actual.png" width="520" alt="Predicted versus actual revenue chart and residuals versus predicted revenue chart"> | <img src="reports/figures/test_diagnostics.png" width="520" alt="Test set diagnostics showing actual versus predicted, residuals versus predicted, and residual distribution"> |
| **What it shows:** XGBoost predictions track the diagonal closely on the fixed holdout split, while residuals highlight remaining high-error cases. | **What it shows:** the test diagnostics combine fit, residual pattern, and residual distribution checks in one reviewer-friendly view. |

| Prediction intervals | Segment error analysis |
|---|---|
| <img src="reports/figures/prediction_intervals.png" width="520" alt="Prediction interval chart with point estimates, 80 percent interval band, and actual revenue points"> | <img src="reports/figures/error_by_category.png" width="520" alt="Mean absolute error by store type and store size"> |
| **What it shows:** the served model includes q10/q90 uncertainty ranges; the notebook reports 85.7% held-out coverage after clamping. | **What it shows:** model error is reviewed by business segments, making it clear where operational users should apply extra caution. |

### Business and Data Understanding

| Target distribution | EDA revenue drivers |
|---|---|
| <img src="reports/figures/target_distribution.png" width="520" alt="Target distribution of quarterly revenue on raw and log scales"> | <img src="reports/figures/eda_revenue_drivers.png" width="520" alt="EDA charts showing revenue by store type, city tier, MRP, and store age"> |
| **What it shows:** the target is a realistic, skewed retail revenue variable with mean and median documented for modeling context. | **What it shows:** revenue varies by store format, city tier, MRP, and store age, giving business context before modeling. |

| Revenue by category | Numeric correlation matrix |
|---|---|
| <img src="reports/figures/revenue_by_category.png" width="520" alt="Median revenue by store type and top product types"> | <img src="reports/figures/correlation_heatmap.png" width="360" alt="Numeric feature correlation matrix"> |
| **What it shows:** store type and product category differences are summarized in business-readable revenue terms. | **What it shows:** Product_MRP and Product_Weight have the strongest numeric correlation with the revenue target in this feature set. |

### Explainability and Training Evidence

| SHAP global explanation | SHAP beeswarm |
|---|---|
| <img src="reports/figures/shap_summary.png" width="430" alt="SHAP summary plot for top model drivers"> | <img src="reports/figures/shap_beeswarm.png" width="430" alt="SHAP beeswarm plot showing feature impact on revenue predictions"> |
| **What it shows:** global SHAP analysis identifies the strongest drivers behind the model's predictions rather than relying only on aggregate metrics. | **What it shows:** feature values are connected to prediction impact, helping reviewers see how revenue drivers move forecasts up or down. |

| XGBoost feature importance | Local SHAP waterfall for worst prediction |
|---|---|
| <img src="reports/figures/feature_importance.png" width="520" alt="Top 15 XGBoost gain importance features"> | <img src="reports/figures/shap_waterfall_worst.png" width="430" alt="SHAP waterfall plot explaining the worst holdout prediction"> |
| **What it shows:** tree gain importance provides a second view of influential encoded features. | **What it shows:** the project inspects individual failure cases, not just average performance. |

| Optuna convergence |
|---|
| <img src="reports/figures/optuna_convergence.png" width="620" alt="Optuna convergence plot for XGBoost hyperparameter search"> |
| **What it shows:** XGBoost hyperparameters were tuned through a tracked search process, and the convergence plot documents how the best validation RMSE evolved. |

## Business Problem

SuperKart needs a way to estimate quarterly revenue for a store-product pair before making planning decisions. The business use cases are:

- Prioritize high-revenue products for shelf-space planning.
- Support procurement planning with expected revenue and uncertainty ranges.
- Compare model residuals across store formats and product categories.
- Identify segments where the model is less reliable before using predictions operationally.

This is not a time-series forecasting system. The dataset has no transaction date or quarter index, so the model is best described as tabular revenue prediction for quarterly aggregate sales.

## Dataset

| Property | Value |
|---|---|
| Dataset | SuperKart sales data, adapted from BigMart Sales |
| Expected local file | `data/raw/SuperKart.csv` after the user obtains the dataset |
| Verified shape | 8,763 rows x 12 raw columns |
| Target | `Product_Store_Sales_Total`, quarterly revenue in USD |
| Raw ID column | `Product_Id`, dropped before modeling |
| Raw feature columns | Product weight, sugar content, allocated area, product type, MRP, store ID, establishment year, store size, city tier, store type |
| Source attribution | BigMart Sales dataset on Kaggle, as documented in `data/README.md` |
| Dataset license note | `data/README.md` describes the data as public Kaggle competition data and not for commercial use |

The raw CSV is excluded from the cleaned public repository surface. Place the dataset at `data/raw/SuperKart.csv` before rerunning training.

## Methodology

The modeling pipeline is implemented in `src/` and reused by the notebook.

1. Load and validate the raw CSV with `src/preprocessing.py::load_data`.
2. Clean deterministic labels and drop `Product_Id`.
3. Engineer two deterministic features:
   - `store_age = 2013 - Store_Establishment_Year`
   - `price_visibility_ratio = Product_MRP * Product_Allocated_Area`
4. Split rows into train and test with `test_size=0.2` and `random_state=42`.
5. Fit a scikit-learn preprocessing pipeline on training data only:
   - median imputation and scaling for numeric features
   - one-hot encoding with `handle_unknown="ignore"` for categorical features
6. Train and compare baseline, Linear Regression, Random Forest, and XGBoost models.
7. Report selected-model metrics overall and grouped by `Store_Id`.
8. Save the selected XGBoost point model, q10/q90 quantile models, and preprocessor under `models/`.

## Evaluation and Interpretation

The final XGBoost model reaches RMSE $281.04 and MAPE 4.23% on the fixed holdout split. The naive baseline RMSE is $1,068.19, so the model reduces RMSE by 73.7% against a training-mean predictor.

The selected serving model is not the lowest-RMSE point model. Random Forest performs slightly better on RMSE, MAE, MAPE, and R2. XGBoost is selected because this project serves a point estimate and interval estimates from q10/q90 quantile models.

Notebook cell 35 reports:

| Interval metric | Value |
|---|---:|
| Nominal interval | 80% q10/q90 |
| Held-out coverage after clamping | 85.7% |
| Average interval width | $602.18 |
| Quantile crossings after clamping | 0 |

The interval coverage result should be treated as a diagnostic, not a formal calibration guarantee.

## Error Analysis and Explainability

The notebook includes residual diagnostics, segment-level error analysis, and SHAP explanations.

Key error findings from notebook cell 37:

| Segment | Median absolute error ($) | Mean absolute error ($) | Test rows |
|---|---:|---:|---:|
| Departmental Store | 82.39 | 181.52 | 269 |
| Supermarket Type1 | 57.71 | 151.83 | 327 |
| Food Mart | 50.16 | 114.94 | 248 |
| Supermarket Type2 | 37.47 | 82.62 | 909 |

Notebook cell 39 reports the highest mean absolute SHAP drivers:

| Feature | Mean absolute SHAP |
|---|---:|
| `Product_MRP` | 390.99 |
| `Store_Id_OUT002` | 283.77 |
| `Store_Id_OUT003` | 254.18 |
| `Product_Weight` | 162.14 |
| `Store_Establishment_Year` | 99.01 |

The strong `Store_Id` contribution is useful for in-sample store-product prediction, but it also means the random split can overstate performance for unseen stores.

## Business Recommendations

- Use the model as a decision-support tool for known stores and known product categories, not as a general forecast for new markets.
- Use prediction intervals when ranking replenishment risk, not only the point forecast.
- Review high-error segments before operational use; Departmental Store has the highest mean absolute error in the held-out sample.
- Treat `Product_MRP` and store identity as predictive signals, not causal levers. SHAP values describe model behavior, not guaranteed revenue lift from changing price or store strategy.
- Add promotion, seasonality, foot traffic, inventory, and local market features before using this for production planning.

No dollar business impact estimate is claimed here because the audited README claim was not traceable to the executed notebook output.

## Limitations

1. **Not true time-series forecasting.** There is no date, quarter, lag, seasonality, or time-based validation column.
2. **Random split store overlap.** The same store IDs can appear in both train and test, which can make metrics optimistic for unseen-store generalization.
3. **Small store universe.** The current CSV contains four store IDs: `OUT001`, `OUT002`, `OUT003`, and `OUT004`.
4. **Dataset redistribution unresolved.** The raw CSV is not part of the cleaned public repository surface; obtain it according to the source dataset terms before rerunning training.
5. **Intervals are not formally calibrated.** The notebook reports held-out coverage, but there is no calibration procedure.
6. **External deployment can drift.** The Hugging Face Space was manually checked on June 11, 2026, but it should be re-tested after dependency, artifact, or platform changes.

## Reproducibility

Project configuration:

| Item | Value |
|---|---|
| Python | 3.10+ stated in project files |
| Random seed | 42 |
| Reproducible training command | `make train` |
| Equivalent Python command | `python -m src.train --data data/raw/SuperKart.csv --out models/ --tune` |
| Fast non-reproduction command | `make train-fast` |
| Metrics file | `reports/metrics.json`, including `xgboost.by_store` after retraining |
| Model card | `reports/model_card.md` |
| Tests | `tests/` |
| CI workflow | `.github/workflows/ci.yml` |

Audit note: the development requirements now include `httpx` for FastAPI/Starlette `TestClient`; the earlier `httpx2` entry did not satisfy `test_api.py` in a clean environment.

## Repository Structure

```text
.
+-- README.md
+-- requirements.txt
+-- requirements-app.txt
+-- pyproject.toml
+-- Makefile
+-- Dockerfile
+-- .dockerignore
+-- .gitignore
+-- LICENSE
+-- data/
|   +-- README.md
+-- notebooks/
|   +-- 01_eda_modeling.ipynb
+-- src/
|   +-- config.py
|   +-- preprocessing.py
|   +-- train.py
|   +-- predict.py
|   +-- api.py
+-- app/
|   +-- streamlit_app.py
+-- models/
|   +-- preprocessor.joblib
|   +-- superkart_xgb_v1.joblib
|   +-- superkart_xgb_q10.joblib
|   +-- superkart_xgb_q90.joblib
|   +-- model_metadata.json
+-- reports/
|   +-- metrics.json
|   +-- model_card.md
|   +-- figures/
+-- tests/
|   +-- conftest.py
|   +-- test_app_import.py
|   +-- test_api.py
|   +-- test_inference_sample.py
|   +-- test_model_artifact.py
|   +-- test_model_inference.py
|   +-- test_predict.py
|   +-- test_requirements_imports.py
|   +-- test_preprocessing.py
+-- .github/
    +-- workflows/
        +-- ci.yml
```

## How to Run Locally

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Dependency files:

| File | Purpose |
|---|---|
| `requirements.txt` | Full development, training, notebook, testing, and local API environment. |
| `requirements-app.txt` | Lightweight Streamlit inference container environment used by the Dockerfile. |

Rebuild the committed Optuna-tuned model artifacts:

```bash
make train
```

For a faster development-only run with default XGBoost parameters:

```bash
make train-fast
```

Run the Streamlit app:

```bash
streamlit run app/streamlit_app.py
```

Optional API backend for local review:

```bash
make api
```

Run tests after dependencies are installed:

```bash
make test
```

## Deployment Notes

Primary deployment target: Hugging Face Spaces with Streamlit.

The primary app entry point is:

```bash
streamlit run app/streamlit_app.py
```

The app loads saved artifacts from `models/`, caches loading with Streamlit, validates inputs, and handles missing artifact files with a user-facing error. 

The repo also retains a FastAPI backend for API review. It exposes:

- `GET /health`
- `POST /predict`

The Dockerfile runs the Streamlit app:

```bash
docker build -t superkart-streamlit .
docker run -p 8501:8501 superkart-streamlit
```

The Hugging Face Space and Streamlit health endpoint were manually checked on June 11, 2026. The Dockerfile is retained for reproducible local container review, but this README no longer claims Docker CI/build passing unless the Docker build is rerun.

## License and Attribution

Code license: MIT. See `LICENSE`.

Dataset attribution: SuperKart sales data adapted from the BigMart Sales dataset on Kaggle, as documented in `data/README.md`.

Dataset license note: `data/README.md` states that the data is public Kaggle competition data and not for commercial use. Confirm redistribution rights before publishing the raw CSV.

## Author and Links

Created by **Andrey Loskutov** as part of a professional Data Science / ML / AI / Analytics portfolio.

- GitHub: [andreyloskutov](https://github.com/andreyloskutov)
- LinkedIn: [Andrey Loskutov](https://www.linkedin.com/in/andreyloskutov/) 
- Website: [Website](https://www.andreyloskutov.com)
- Live Demo: [SuperKart Revenue Prediction](https://huggingface.co/spaces/andreyloskutov/superkart-revenue-prediction)
- Repository: [SuperKart Revenue Prediction](https://github.com/andreyloskutov/superkart-revenue-forecasting)
