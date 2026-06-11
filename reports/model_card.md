# Model Card: SuperKart Revenue Forecasting

*Format adapted from the [Google Model Card](https://modelcards.withgoogle.com/about) standard.*

---

## Model Details

| Property | Value |
|----------|-------|
| **Model name** | SuperKart XGBoost Revenue Forecaster v1 |
| **Algorithm** | XGBRegressor (gradient boosted trees) |
| **Tuning** | Optuna (50 trials, minimise 5-fold CV RMSE on training data) |
| **Version** | 1.0.0 |
| **Training date** | See `reports/metrics.json` |
| **Author** | Andrey Loskutov |
| **License** | MIT |
| **Artifact** | `models/superkart_xgb_v1.joblib` |

---

## Intended Use

**Primary use case:** Predict quarterly store-product revenue for a regional retail chain
to support procurement planning, shelf-space allocation, and staffing decisions.

**Intended users:** Retail operations analysts, procurement managers, supply chain teams.

**Integration:** Served via FastAPI REST endpoint (`POST /predict`). Designed to be embedded
in existing ERP or procurement systems.

---

## Out-of-Scope Uses

- **Daily or weekly forecasting.** The model is trained on quarterly aggregates. Sub-quarterly
  predictions are not meaningful with this model.
- **Multi-step-ahead forecasting.** No temporal dependency structure is modelled - the model
  treats each store-product pair as independent.
- **New store types or product categories not present in training data.** The OHE preprocessor
  uses `handle_unknown='ignore'`, so unseen categories will be silently zeroed out, potentially
  producing unreliable estimates.
- **Causal inference.** Feature importance and SHAP values describe the model's learned
  associations - not causal effects. Do not use them to conclude that changing MRP will
  directly produce a predicted revenue change in isolation.

---

## Training Data

- **Dataset:** SuperKart Sales Data (~8,500 store-product observations)
- **Source:** Adapted from the BigMart Sales dataset (Kaggle, public)
- **Target:** `Product_Store_Sales_Total` (USD, quarterly)
- **Train split:** 80% (random row split, seed=42)
- **Preprocessing:** sklearn Pipeline - `SimpleImputer(strategy='median')` + `StandardScaler` for numeric features; `OneHotEncoder(handle_unknown='ignore')` for categorical. All transformers fitted on training data only - no test-set leakage.

See `data/README.md` for full feature descriptions.

---

## Evaluation Data

- **Test split:** 20% held-out (random row split, same seed as train split)
- **Leakage risk:** Random row splitting allows the same store to appear in both train
  and test (with different products). This inflates test metrics slightly vs. a strict
  group-split by Store_Id. This limitation is acknowledged and documented in the notebook.

---

## Metrics (Test Set, 20% random holdout, seed=42)

| Model | RMSE ($) | MAE ($) | MAPE (%) | R² |
|-------|----------|---------|----------|-----|
| Naive baseline (training mean) | 1,068 | 841 | 33.6 | 0.000 |
| Linear Regression | 435 | 257 | 9.6 | 0.834 |
| Random Forest | **279** | 113 | **4.0** | **0.932** |
| **XGBoost (Optuna-tuned)** | 281 | 115 | 4.2 | 0.931 |

All values from `reports/metrics.json` (single fixed-seed run, seed=42). Random Forest and XGBoost perform near-identically - XGBoost is deployed for its native quantile regression support.

`src.train` now writes selected XGBoost metrics grouped by `Store_Id` under
`reports/metrics.json -> xgboost.by_store` whenever training is rerun from the
raw CSV. Because `data/raw/SuperKart.csv` is excluded from the public checkout,
the current committed metrics file should be treated as the prior overall
random-holdout report until those per-store numbers are regenerated locally.

*Quantile models (q10/q90) provide 80% prediction intervals for inventory buffering. Empirical coverage has not been verified on held-out data - see Limitations.*

---

## Ethical Considerations

- **No personally identifiable information (PII)** is present in the dataset.
- **No protected attributes** (race, age, gender, etc.) are used as features.
- The dataset reflects historical retail pricing patterns in a specific regional context.
  These patterns may embed existing market concentration biases (e.g., certain store types
  in certain locations systematically outperform others for structural reasons unrelated to
  the features in this model). Predictions should not be used to justify disinvestment in
  lower-performing stores without additional analysis.

---

## Limitations

1. **Dataset scale.** ~8,500 rows is small for a production forecasting model. Results on
   larger or more diverse retail datasets may differ.
2. **No temporal structure.** The model does not capture seasonality, promotions, or trend.
   A time-series model (Prophet, ARIMA, temporal XGBoost) would be more appropriate for
   true forecasting tasks.
3. **Store-level leakage.** Random row split means test-set stores were seen in training.
   Holdout-by-store evaluation would give a more conservative (and realistic) metric.
4. **Feature gaps.** Promotional activity, competitor pricing, weather, foot traffic, and
   local demographics are not in the dataset but are known drivers of retail revenue.
5. **MRP as a proxy.** Product_MRP is the strongest predictor, but MRP is set by the
   manufacturer - the model partially captures price-tier effects rather than true demand.

---

## Recommended Next Improvements

1. Time-series cross-validation (expanding window) to produce honest out-of-sample metrics.
2. Group split by Store_Id to eliminate store-level leakage.
3. Add SHAP explanations to the API response for per-prediction interpretability.
4. MLflow model registry for versioning and promotion (staging → production).
5. Probabilistic calibration check: verify that the q10/q90 intervals achieve ~80% empirical coverage.
