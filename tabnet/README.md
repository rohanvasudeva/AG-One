# TabNet Crop Yield Prediction

Standalone TabNet experiment for Indian crop yield (tonnes/hectare). Reads the existing modeling table; does **not** modify `ml/` or `data/processed/`.

TabNet (Attentive Interpretable Tabular Learning) uses sequential attention over features. Useful here as a neural baseline against the sklearn models.

## Data

Source: `data/processed/crop_yield_modeling_table.csv` (same as baseline)

| | |
|--|--|
| Target | `yield_tonnes_ha` (t/ha); filter ≤0 or >100 |
| Categorical | state, district, crop, season |
| Numeric | year_start, weather (T/RH/precip/wind), fertiliser NPK, soil pH/OC/NPK |
| Excluded | area_ha, production_tonnes (leakage) |
| Rows | 318,802 · fit 210,288 · val 37,110 · test 71,404 |

**Split:** train period `year_start` ≤ 2015; test ≥ 2016 (same chronological test as baseline). Validation = 15% random holdout from the training period only (seed 42). Medians / category maps fit on the fit split only.

## Model

`TabNetRegressor` (`pytorch-tabnet`): `n_d=n_a=16`, `n_steps=5`, `gamma=1.5`, `lambda_sparse=1e-3`, Adam `lr=0.02`, `mask_type=entmax`, `max_epochs=100`, `patience=15`, `batch_size=4096` (raised from 1024 for CPU), `virtual_batch_size=128`. Trained on CPU.

## Results (test set, t/ha)

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | 2.719 | 5.830 | 0.761 |
| Decision Tree | 1.650 | 3.887 | 0.894 |
| Random Forest | 1.417 | 3.589 | 0.909 |
| TabNet | 1.679 | 4.139 | 0.879 |

TabNet beats linear regression, trails Random Forest and Decision Tree on this split. Top importance: **crop**, season, RH, soil K, monsoon precip (not causal — attention/importance only).

Outputs: `results/` (metrics, predictions, plots, training log). Model: `models/crop_yield_tabnet.zip`. Prep metadata: `preprocessing/`.

## Run

```bash
py -3 -m pip install -r tabnet/requirements.txt
py -3 tabnet/train.py
```

Or from project root after `cd` / `PYTHONPATH=.`.

## Limits

Same data limits as baseline (capital weather, state soil, sparse fertiliser). TabNet did not beat RF here; needs tuning / GPU / crop-wise models. Attention ≠ causation.
