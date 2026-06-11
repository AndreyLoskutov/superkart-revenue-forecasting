# Data

## Dataset: SuperKart Sales Data

| Property | Value |
|----------|-------|
| Rows | ~8,763 store-product observations |
| Columns | 12 (10 features + 1 ID + 1 target) |
| Target | `Product_Store_Sales_Total` (USD, continuous) |
| Origin | Adapted from the [BigMart Sales dataset](https://www.kaggle.com/datasets/brijbhushannanda1979/bigmart-sales-data) |
| License | Public / Kaggle competition data - not for commercial use |

## Features

| Column | Type | Description |
|--------|------|-------------|
| `Product_Id` | string | Product identifier (dropped before modelling) |
| `Product_Weight` | float | Product weight in kg - ~3% missing |
| `Product_Sugar_Content` | categorical | `Low Sugar`, `Regular`, `No Sugar` |
| `Product_Allocated_Area` | float | Fraction of shelf area (0.001 – 0.5) |
| `Product_Type` | categorical | Product category (16 categories) |
| `Product_MRP` | float | Maximum Retail Price in USD |
| `Store_Id` | categorical | OUT001, OUT002, OUT003, OUT004 |
| `Store_Establishment_Year` | int | Year store opened (1985 – 2010) |
| `Store_Size` | categorical | `Small`, `Medium`, `High` - ~28% missing |
| `Store_Location_City_Type` | categorical | `Tier 1`, `Tier 2`, `Tier 3` |
| `Store_Type` | categorical | `Supermarket Type1/2`, `Departmental Store`, `Food Mart` |
| `Product_Store_Sales_Total` | float | **Target**: quarterly revenue (USD) |

## Setup Instructions

This file is **not committed** to the repository (raw data is gitignored).

1. Download `SuperKart.csv` from Kaggle (BigMart Sales Data) or from the project
   owner directly.
2. Place the file here:

   ```
   data/
   └── raw/
       └── SuperKart.csv   ← place file here
   ```

3. Run training:

   ```bash
   make train
   # or: python -m src.train --data data/raw/SuperKart.csv --out models/
   ```

## Missing Value Notes

- `Product_Weight` (~3% missing): filled with per-product-type median during preprocessing.
- `Store_Size` (~28% missing): filled with `'Unknown'` category (not mode-imputed, to avoid
  label leakage assumptions about stores whose sizes were not recorded).

See `src/preprocessing.py → clean_data()` for the exact implementation.
