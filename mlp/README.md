# MLP Crop Yield Prediction

Standalone Multi-Layer Perceptron (feedforward neural net) for Indian crop yield (tonnes/hectare). Reads the shared modeling table; does **not** modify `ml/` or `tabnet/`.

An MLP stacks fully connected layers with nonlinear activations to learn tabular feature→yield mappings. Useful as a neural baseline next to sklearn trees and TabNet.

## Data

Source: `data/processed/crop_yield_modeling_table.csv`

| | |
|--|--|
| Target | `yield_tonnes_ha` (t/ha); filter ≤0 or >100 |
| One-hot | state, crop, season |
| Frequency | district (high cardinality) |
| Numeric | year + weather + fertiliser NPK + soil (median impute, z-score) |
| Excluded | area_ha, production_tonnes |
| Rows | 318,802 · fit 210,288 · val 37,110 · test 71,404 |

**Split:** train period ≤ 2015; test ≥ 2016. Validation = 15% of training period (seed 42). Preprocessing fit on the fit split only.

## Architecture

`Input (109) → 512 (BN, ReLU, Drop 0.30) → 256 (BN, ReLU, Drop 0.25) → 128 (ReLU, Drop 0.15) → 64 (ReLU) → 1`

Dense layers learn combinations; ReLU adds nonlinearity; BatchNorm stabilizes early layers; Dropout reduces overfitting; single linear output for regression.

## Training

Adam `lr=0.001`, `weight_decay=1e-5`, MSE loss, batch 512, max 200 epochs, early stopping patience 20 (val MAE), `ReduceLROnPlateau`. Device: CPU (CUDA unavailable here). Best checkpoint by validation MAE.

## Results (test set, t/ha)

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | 2.719 | 5.830 | 0.761 |
| Decision Tree | 1.650 | 3.887 | 0.894 |
| Random Forest | 1.417 | 3.589 | 0.909 |
| TabNet | 1.679 | 4.139 | 0.879 |
| MLP | 1.321 | 3.637 | 0.907 |

MLP has the lowest MAE; Random Forest still leads slightly on RMSE/R². Permutation importance (MAE increase): crop group dominates, then season/state/weather/soil groups.

Outputs: `results/`. Model: `models/crop_yield_mlp.pt`. Prep: `preprocessing/preprocessing_metadata.json`.

## Run

```bash
py -3 -m pip install -r mlp/requirements.txt
py -3 mlp/train.py
```

## Limits

Same data limits as other experiments. Importance is permutation-based, not causal. Next: embeddings for district/crop, deeper tuning, GPU, crop-wise models.
