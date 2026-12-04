# Hybrid Stacking Crop Yield Prediction

Standalone stacking ensemble combining **MLP**, **TabNet**, and **CatBoost** with a **Ridge** meta-learner. Does not modify `ml/`, `mlp/`, `tabnet/`, or `catboost/`.

Stacking trains a second-level model on base-model predictions. To avoid leakage, meta-training uses **chronological out-of-fold (OOF)** predictions only — never in-sample predictions from models trained on the same rows.

## Architecture

```text
Input → MLP / TabNet / CatBoost → (p1, p2, p3) → Ridge / weighted / mean → yield (t/ha)
```

Final test base predictions come from the existing production models (trained on ≤2015). The meta-learner is fit on OOF predictions from expanding-window fold re-trains.

## Data & split

- Source: `data/processed/crop_yield_modeling_table.csv`
- Target: `yield_tonnes_ha` (t/ha)
- Features: state, district, crop, season, year, weather, fertiliser, soil
- Train ≤2015 · Test ≥2016
- OOF: 4 expanding windows (val 2009–10, 2011–12, 2013–14, 2015); years before 2009 have no OOF rows
- Valid OOF records: **90,643**
- Each base model keeps its own preprocessing (adapters in `adapters.py`)

## OOF note

Fold TabNet/MLP use fewer epochs than production (compute). Rare TabNet OOF blow-ups are **clipped to [0, 100] t/ha** before meta-training. Documented in metadata.

## Ensembles

| Method | How weights chosen |
|--------|--------------------|
| Simple mean | Equal 1/3 |
| Weighted average | Non-negative simplex grid on OOF MAE |
| Ridge stacking | `Ridge(alpha)` picked on time-split OOF |

**Selected final method (by OOF MAE): weighted average** — weights ≈ MLP 0.60, TabNet 0.00, CatBoost 0.40.

## Results (test, t/ha)

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | 2.719 | 5.830 | 0.761 |
| Decision Tree | 1.650 | 3.887 | 0.894 |
| Random Forest | 1.417 | 3.589 | 0.909 |
| MLP | 1.321 | 3.637 | 0.907 |
| TabNet | 1.677 | 4.138 | 0.879 |
| CatBoost | 1.312 | 3.545 | 0.911 |
| Hybrid — Simple Mean | 1.326 | 3.502 | 0.914 |
| Hybrid — Weighted Average | 1.266 | 3.468 | 0.915 |
| Hybrid — Ridge Stacking | 1.265 | 3.420 | 0.918 |

Best individual: CatBoost (MAE). Best ensemble on test: Ridge (RMSE/R²); OOF-selected deploy method: **Weighted**. Both hybrids beat all single models on MAE.

Ridge coefficients (not %): CatBoost ≫ MLP ≫ TabNet. Crop-wise: `results/crop_wise_metrics.csv`.

## Run

```bash
py -3 -m pip install -r hybrid/requirements.txt
py -3 -m hybrid.train
```

## Limits

OOF neural folds use reduced epochs; TabNet can be unstable on some folds (clipping applied). Multi-crop metrics still dominate. Next: crop-wise stacking, calibrated uncertainty, richer meta-features.
