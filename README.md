# AG-One — Crop Yield Prediction

Indian crop-yield modeling from MoA district APY plus compatible weather, fertiliser, and soil features. Experiments compare classical ML, neural nets, CatBoost, and a stacking hybrid. Target: **yield (tonnes/hectare)**.

## Quick start

```bash
# Data collectors (optional refresh)
py -3 scripts/data_collection/run_all.py

# Baseline sklearn (LR / DT / RF)
py -3 -m pip install scikit-learn joblib matplotlib numpy
py -3 ml/train_crop_yield.py

# MLP / TabNet / CatBoost / Hybrid (see each folder’s requirements)
py -3 -m pip install -r mlp/requirements.txt
py -3 mlp/train.py
py -3 -m pip install -r tabnet/requirements.txt
py -3 tabnet/train.py
py -3 -m pip install -r catboost/requirements.txt
py -3 catboost/train.py
py -3 -m pip install -r hybrid/requirements.txt
py -3 -m hybrid.train
```

## Layout

```text
data/          raw + processed agri datasets
scripts/       data collection & cleaning
ml/            sklearn baseline
mlp/           PyTorch MLP
tabnet/        TabNet
catboost/      CatBoost
hybrid/        stacking ensemble (MLP+TabNet+CatBoost)
reports/       PDF report generators
```

## Modeling facts (verified)

| Item | Value |
|------|--------|
| Modeling table | `data/processed/crop_yield_modeling_table.csv` |
| Rows | 318,802 |
| Train / test | 247,398 (≤2015) / 71,404 (≥2016) |
| Target | `yield_tonnes_ha` (t/ha) |
| Leakage excluded | `area_ha`, `production_tonnes` |

### Test metrics (t/ha)

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | 2.719 | 5.830 | 0.761 |
| Decision Tree | 1.650 | 3.887 | 0.894 |
| Random Forest | 1.417 | 3.589 | 0.909 |
| MLP | 1.321 | 3.637 | 0.907 |
| TabNet | 1.679 | 4.139 | 0.879 |
| CatBoost | 1.313 | 3.545 | 0.911 |
| Hybrid Weighted | 1.266 | 3.468 | 0.915 |
| Hybrid Ridge | 1.265 | 3.420 | 0.918 |

Best individual: **CatBoost**. Best ensemble (test RMSE/R²): **Hybrid Ridge**. OOF-selected deploy method: **Weighted** average.

## Reports

- `Crop_Yield_Model_Experiments_and_Results.pdf`
- `Crop_Yield_Project_Explanation_and_Viva_Guide.pdf`

Regenerate: `py -3 reports/run_all.py`

## Notes

- Experiments are isolated; do not mix their artifacts.
- Local folder `catboost/` can shadow the PyPI package—hybrid training adjusts `sys.path` accordingly.
- Weather is state-capital reanalysis; soil is state SHC medians; fertiliser history is sparse pre-~2013.
