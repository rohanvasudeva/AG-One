# Crop Yield Prediction (Baseline)

Predicts Indian crop yield (tonnes/hectare) with a simple scikit-learn regression baseline. Uses real MoA APY data only — no synthetic rows. Area and production are not used as features (target leakage).

## Data

| Role | Source |
|------|--------|
| Target + crop/location/time | MoA district APY (`data/processed/moa_district_apy_1997_2020_cleaned.csv`) |
| Weather | NASA POWER state capitals → state–year aggregates |
| Fertiliser | RBI Table 89 state NPK (sparse before ~2013) |
| Soil | SHC state medians (static) |

- **Rows:** 318,802 · **Train / test:** 247,398 / 71,404
- **Split:** chronological (`year_start` ≤ 2015 train, ≥ 2016 test)
- **Target:** `yield_tonnes_ha` (t/ha); drop yield ≤ 0 or > 100
- **Features:** state, district, crop, season, year, weather (T/RH/precip/wind), fertiliser NPK, soil pH/OC/NPK
- **Not joined:** IMD subdivision rainfall, irrigation, pesticides, market prices (incompatible keys)
- Modeling table: `data/processed/crop_yield_modeling_table.csv`

## Models

Linear Regression · Decision Tree (`max_depth=12`, `min_samples_leaf=50`) · Random Forest (`n_estimators=100`, `max_depth=16`, `min_samples_leaf=20`). Shared preprocessing pipeline (impute → encode → scale). Best by test R² saved to `models/best_crop_yield_model.pkl`.

## Results (test set, t/ha)

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Linear Regression | 2.719 | 5.830 | 0.761 |
| Decision Tree | 1.650 | 3.887 | 0.894 |
| Random Forest | 1.417 | 3.589 | 0.909 |

Random Forest is best. Crop type dominates importance (~80%), then state and soil N. MAE/RMSE are in tonnes per hectare.

Plots and CSVs: `results/`.

## Run

```bash
py -3 -m pip install scikit-learn joblib matplotlib numpy
py -3 ml/train_crop_yield.py
```

## Predict

```python
import joblib
import numpy as np

art = joblib.load("ml/models/best_crop_yield_model.pkl")
pipe = art["pipeline"]

# [state, district, crop, season, year, t_mean, t_max, t_min, rh,
#  precip, monsoon_precip, wind, fert_npk, ph, oc, N, P, K]
row = np.array([[
    "Maharashtra", "PUNE", "Rice", "Kharif", 2018,
    26, 34, 18, 65, 900, 700, 2.5, 150, 7.0, 0.6, 280, 25, 180
]], dtype=object)

print(float(pipe.predict(row)[0]), "t/ha")
```

## Limits

Capital weather and state soil blur district detail; fertiliser coverage ~37%; multi-crop scale inflates R². Next: crop-wise models, district rainfall/irrigation, spatial CV.
