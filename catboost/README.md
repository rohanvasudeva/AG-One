# CatBoost Crop Yield Prediction

Standalone CatBoost gradient-boosting experiment for Indian crop yield (tonnes/hectare). Reads the shared modeling table; does **not** modify `ml/`, `mlp/`, or `tabnet/`.

CatBoost builds an ensemble of decision trees with ordered boosting and **native categorical handling** (no one-hot required). Strong fit for mixed tabular agri data and a candidate base learner for stacking.

## Data

Source: `data/processed/crop_yield_modeling_table.csv`

| | |
|--|--|
| Target | `yield_tonnes_ha` (t/ha); filter ≤0 or >100 |
| Categorical | state, district, crop, season (native CatBoost cats) |
| Numeric | year, weather, fertiliser NPK, soil (NaNs left for CatBoost) |
| Excluded | area_ha, production_tonnes |
| Rows | 318,802 · fit 210,288 · val 37,110 · test 71,404 |

**Split:** train period ≤ 2015; test ≥ 2016. Validation = 15% of training period (seed 42).

## Model

`CatBoostRegressor`: iterations 2000, lr 0.05, depth 8, RMSE loss/eval, `l2_leaf_reg=5`, Bayesian bootstrap, early stopping (`od_wait=100`), `use_best_model=True`. GPU used when available.

## Results (test set, t/ha)

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | 2.719 | 5.830 | 0.761 |
| Decision Tree | 1.650 | 3.887 | 0.894 |
| Random Forest | 1.417 | 3.589 | 0.909 |
| TabNet | 1.679 | 4.139 | 0.879 |
| MLP | 1.321 | 3.637 | 0.907 |
| CatBoost | 1.313 | 3.545 | 0.911 |

CatBoost leads on RMSE and R²; MAE is essentially tied with MLP. Feature importance (PredictionValuesChange) is dominated by **crop**, then location/season/weather — importance ≠ causation. Crop-wise MAE/RMSE/R²: `results/crop_wise_metrics.csv`.

## Run

```bash
py -3 -m pip install -r catboost/requirements.txt
py -3 catboost/train.py
```

## Limits

Same data limits as other experiments. Multi-crop scale inflates global R²; crop-wise metrics show uneven error. Optional deeper tuning / stacking next.
