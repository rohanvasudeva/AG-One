"""≥100 viva Q&A items grounded in AG-One verified facts."""

QA = []


def add(cat, q, a):
    QA.append((cat, q, a))


# A Intro
add("A", "What is your project?",
    "AG-One predicts Indian crop yield in tonnes per hectare using supervised ML/DL on MoA district APY joined with weather, fertiliser, and soil features.")
add("A", "What problem are you solving?",
    "Estimating crop yield under varying location, crop, season, weather, and soil/fertiliser conditions to support planning when field surveys are slow or incomplete.")
add("A", "Why crop yield prediction?",
    "Yield drives food security, farm income, and policy. Historical digital records let us learn patterns that humans cannot track at national scale.")
add("A", "Main objective?",
    "Build a reproducible pipeline: collect/clean data, train multiple models fairly, evaluate with MAE/RMSE/R², and test a stacking hybrid.")
add("A", "Expected outcome?",
    "A verified baseline-to-hybrid comparison with saved models and metrics on a chronological 2016+ test set.")
add("A", "Novelty?",
    "Independent experiments (sklearn, MLP, TabNet, CatBoost) plus time-aware OOF stacking, with strict leakage controls and documented incompatible data that was not forced into joins.")
add("A", "Practical applications?",
    "Planning estimates, scenario analysis, research baselines—not automatic fertiliser prescriptions or causal advice.")
add("A", "Who can use this?",
    "Researchers, students, and analysts needing an open, reproducible Indian yield modeling baseline.")
add("A", "Why important in India?",
    "India has diverse crops, climates, and districts; MoA APY and related public data enable large-scale learning.")
add("A", "Major challenges?",
    "Geo/time mismatches across datasets, sparse fertiliser history, state-level weather/soil proxies, and multi-crop scale differences.")

# B Dataset
add("B", "What is the modeling dataset?",
    "data/processed/crop_yield_modeling_table.csv — 318,802 rows after filters.")
add("B", "Primary yield source?",
    "MoA/DES district Area–Production–Yield (APY), cleaned in processed/moa_district_apy_1997_2020_cleaned.csv.")
add("B", "Target variable?",
    "yield_tonnes_ha — tonnes per hectare.")
add("B", "Train/test sizes?",
    "Train 247,398 (year≤2015); test 71,404 (year≥2016).")
add("B", "Weather source?",
    "NASA POWER daily data at state capitals, aggregated to state–year (~99.7% match).")
add("B", "Soil source?",
    "SHC state medians for pH, OC, N, P, K (~99% match); static, not year-specific.")
add("B", "Fertiliser source?",
    "RBI Table 89 state NPK; only ~37% rows match historically—sparse before ~2013.")
add("B", "Why not IMD rainfall in the model table?",
    "Subdivision geography does not align cleanly with district APY keys/units for a reliable merge.")
add("B", "How did you handle missing fertiliser?",
    "Left as missing for CatBoost; median-imputed inside MLP/TabNet/sklearn pipelines fit on training folds only.")
add("B", "Any fabricated data?",
    "No. Only real collected datasets; no synthetic rows to inflate metrics.")

# C Agri
add("C", "What is crop yield?",
    "Production per unit area; here tonnes per hectare from MoA.")
add("C", "Why NPK matters?",
    "Nitrogen supports vegetative growth; phosphorus roots/energy; potassium stress tolerance—proxied via fertiliser use and soil medians.")
add("C", "What is soil pH?",
    "Acidity/alkalinity affecting nutrient availability; we use SHC state median pH.")
add("C", "Why seasons matter?",
    "Kharif/Rabi/etc. differ in rainfall and temperature regimes, changing attainable yields.")
add("C", "Limitation of capital weather?",
    "One point per state cannot capture district microclimates.")

# D ML fundamentals
add("D", "Supervised learning?",
    "Learn a mapping from labeled inputs (features) to outputs (yield) from historical examples.")
add("D", "Why regression not classification?",
    "Yield is continuous (t/ha), not discrete classes.")
add("D", "Overfitting?",
    "Model fits training noise and fails on new years/regions; we use depth limits, dropout, early stopping, chronological tests.")
add("D", "Underfitting?",
    "Model too simple (e.g., pure linear) misses nonlinear crop interactions.")
add("D", "Data leakage?",
    "Using information not available at prediction time (future years, or area/production that define yield).")
add("D", "How did you prevent leakage?",
    "Excluded area/production features; chronological split; preprocess fit on train only; hybrid OOF for meta-learner.")
add("D", "Bias–variance?",
    "Linear has high bias; deep trees high variance; RF/CatBoost/ensemble balance them.")
add("D", "Feature engineering?",
    "Constructing model-ready inputs: encodings, scaling, joins, filters—without inventing values.")
add("D", "Hyperparameter vs parameter?",
    "Parameters learned from data (weights/coefs); hyperparameters set before training (depth, lr, epochs).")
add("D", "Validation set role?",
    "Tune early stopping / model selection without touching the final ≥2016 test set.")

# E Linear
add("E", "What is Linear Regression?",
    "Models yield as a weighted sum of features plus intercept, fit by least squares.")
add("E", "Equation?",
    "y = β0 + β1x1 + … + βnxn.")
add("E", "Project result?",
    "MAE 2.719, RMSE 5.830, R² 0.761 — weakest verified model.")
add("E", "Why weak here?",
    "Yield–feature relations are nonlinear and crop-heterogeneous.")
add("E", "Loss?",
    "Minimises squared residuals (MSE) in OLS.")

# F DT
add("F", "What is a Decision Tree Regressor?",
    "Partitions feature space into regions; predicts the mean yield in each leaf.")
add("F", "Key hyperparameters here?",
    "max_depth=12, min_samples_leaf=50, random_state=42.")
add("F", "Result?",
    "MAE 1.650, RMSE 3.887, R² 0.894.")
add("F", "Overfitting risk?",
    "Deep trees memorize; we capped depth and raised leaf size.")
add("F", "Advantage?",
    "Captures interactions without assuming linearity.")

# G RF
add("G", "What is Random Forest?",
    "Many trees on bootstrap samples with random features; average predictions.")
add("G", "Why better than one tree?",
    "Averaging reduces variance.")
add("G", "Config?",
    "n_estimators=100, max_depth=16, min_samples_leaf=20.")
add("G", "Result?",
    "MAE 1.417, RMSE 3.589, R² 0.909 — best sklearn baseline.")
add("G", "Feature importance finding?",
    "Crop dominates (~80% grouped importance), then state and soil N.")
add("G", "Artifact?",
    "ml/models/best_crop_yield_model.pkl includes preprocessing pipeline.")

# H MLP
add("H", "What is an MLP?",
    "Feedforward neural network of dense layers with nonlinear activations.")
add("H", "Architecture used?",
    "Input→512 (BN, ReLU, Drop0.3)→256 (BN, ReLU, Drop0.25)→128 (ReLU, Drop0.15)→64 (ReLU)→1.")
add("H", "Optimizer/loss?",
    "Adam lr=0.001, weight_decay=1e-5, MSELoss.")
add("H", "Why scale features?",
    "Gradient-based nets are sensitive to feature magnitude.")
add("H", "Result?",
    "MAE 1.321, RMSE 3.637, R² 0.907; early stopped around epoch 89 (best ~69).")
add("H", "Importance method?",
    "Permutation importance (MAE increase), not raw weights.")
add("H", "Why dropout?",
    "Randomly zero activations in training to reduce co-adaptation/overfitting.")
add("H", "Why batch norm?",
    "Stabilises early layer distributions and can speed training.")
add("H", "Device?",
    "CPU (CUDA unavailable in the training environment).")
add("H", "Why might MLP lose to trees on tabular data?",
    "Trees split directly on mixed cats; NNs need careful encoding/scaling and more tuning.")

# I TabNet
add("I", "What is TabNet?",
    "Deep tabular model using sequential attention masks to select features at each decision step.")
add("I", "Config highlights?",
    "n_d=n_a=16, n_steps=5, gamma=1.5, entmax masks, Adam lr=0.02, max_epochs=100.")
add("I", "Result?",
    "MAE 1.679, RMSE 4.139, R² 0.879 — behind MLP/CatBoost/RF.")
add("I", "Interpretability?",
    "Feature masks/importance show attended features; not causal.")
add("I", "Limitation observed?",
    "Some OOF folds produced unstable large predictions; hybrid clips to [0,100] t/ha.")

# J CatBoost
add("J", "What is CatBoost?",
    "Gradient boosting on decision trees with strong native categorical handling and ordered boosting.")
add("J", "Boosting vs bagging?",
    "Bagging averages independent trees (RF); boosting adds trees sequentially to correct residuals.")
add("J", "Why good for this data?",
    "Many categorical columns (crop/district/state/season) without huge one-hot matrices.")
add("J", "Config?",
    "iterations=2000, lr=0.05, depth=8, RMSE loss, l2_leaf_reg=5, Bayesian bootstrap.")
add("J", "Result?",
    "MAE 1.313, RMSE 3.545, R² 0.911 — best individual model.")
add("J", "Top features?",
    "crop, season, soil_ph, soil_p, weather_t_min, state.")
add("J", "Hardware?",
    "GPU used when CatBoost reported devices available.")

# K Hybrid
add("K", "What is stacking?",
    "Train a meta-learner on base-model predictions to produce a final output.")
add("K", "Base models?",
    "MLP, TabNet, CatBoost.")
add("K", "Meta-learner?",
    "sklearn Ridge with alpha selected on time-aware OOF (best α=10).")
add("K", "Why OOF?",
    "Prevents stacking leakage from using in-sample overly optimistic base predictions.")
add("K", "OOF design?",
    "Four expanding chronological windows inside ≤2015; 90,643 valid OOF rows.")
add("K", "Ensembles compared?",
    "Simple mean, weighted average (OOF MAE grid), Ridge stacking.")
add("K", "Selected deploy method?",
    "Weighted average by OOF MAE — weights ≈ 0.6 MLP, 0.0 TabNet, 0.4 CatBoost.")
add("K", "Test hybrid results?",
    "Weighted MAE 1.266 RMSE 3.468 R² 0.915; Ridge MAE 1.265 RMSE 3.420 R² 0.918.")
add("K", "Did hybrid beat CatBoost?",
    "Yes on MAE/RMSE/R² for both Weighted and Ridge versus CatBoost alone.")
add("K", "Ridge coefficients meaning?",
    "Linear blend weights (CatBoost ~0.86, MLP ~0.17, TabNet ~0.003)—not percentages and not causal importance.")
add("K", "Model diversity?",
    "Neural nets + booster reduce shared error modes; correlated errors limit gains.")
add("K", "If hybrid were worse?",
    "Possible if base errors align or meta overfits OOF; we still report honest comparisons.")

# L Metrics
add("L", "MAE formula meaning?",
    "Average |actual−pred| in t/ha — easy to interpret typical error size.")
add("L", "RMSE meaning?",
    "Sqrt of mean squared error — larger mistakes hurt more.")
add("L", "R² meaning?",
    "1 − SS_res/SS_tot; fraction of variance explained vs predicting the mean. Not 'percent accuracy'.")
add("L", "Can R² be negative?",
    "Yes if predictions beat a constant mean predictor in the wrong direction—seen in some crop-wise slices.")
add("L", "Why multiple metrics?",
    "MAE for typical error; RMSE for tail errors; R² for explained variance.")
add("L", "Best MAE overall?",
    "Hybrid Ridge ≈1.265 t/ha (Weighted ≈1.266).")
add("L", "Best individual?",
    "CatBoost MAE 1.313.")

# M Leakage/validation
add("M", "Why chronological split?",
    "Predict future from past; random splits leak future patterns into training.")
add("M", "Temporal leakage example?",
    "Training on 2018 while testing 2014, or using future weather summaries.")
add("M", "Target leakage example?",
    "Using production and area that mathematically define yield.")
add("M", "Expanding window?",
    "Each fold trains on all earlier years and validates on the next time block.")
add("M", "Preprocessing fit rule?",
    "Fit encoders/scalers/imputers on training fold only, then transform val/test.")
add("M", "Cross-validation vs our split?",
    "We use held-out future years plus OOF time folds—not random k-fold for final claims.")

# N Results
add("N", "Which model performed best overall?",
    "Hybrid Ridge on RMSE/R²; Weighted selected by OOF; CatBoost best single model.")
add("N", "Why is crop so important?",
    "Yield scales differ hugely across crops; models partly learn crop baselines.")
add("N", "Memorizing crop averages?",
    "Possible risk; weather/soil still add signal, but crop-wise models are a future improvement.")
add("N", "Unseen district?",
    "Encoders map unknown cats to UNK/handle_unknown; quality may drop.")
add("N", "Biggest limitation?",
    "State-level weather/soil proxies and incomplete fertiliser history.")
add("N", "Are predictions causal?",
    "No—associative predictive models only.")

# O Implementation
add("O", "Main libraries?",
    "Python, pandas, numpy, scikit-learn, PyTorch, pytorch-tabnet, CatBoost, matplotlib, joblib.")
add("O", "Folder layout?",
    "data/, scripts/data_collection/, ml/, mlp/, tabnet/, catboost/, hybrid/ — isolated experiments.")
add("O", "How to retrain baseline?",
    "py -3 ml/train_crop_yield.py")
add("O", "How to retrain hybrid?",
    "py -3 -m hybrid.train")
add("O", "Model artifacts?",
    "ml/*.pkl, mlp/*.pt, tabnet/*.zip, catboost/*.cbm, hybrid/meta_learner.pkl")
add("O", "Why separate folders?",
    "Prevent overwriting results and keep preprocessing/model versions clear.")
add("O", "Reproducibility?",
    "Fixed seeds (42), documented hypers, saved preprocessing metadata.")

# P Difficult
add("P", "High R² — prove no leakage?",
    "We excluded defining features, used future-year test, fit prep on train only, and OOF for stacking; still not proof of real-world validity.")
add("P", "Could the model only memorize crop means?",
    "Crop dominates importance; ablation/crop-wise models would test residual skill from weather/soil.")
add("P", "New state?",
    "Unknown category handling exists, but expect degraded accuracy without retraining.")
add("P", "Deploy approach?",
    "Serialize pipelines, validate input ranges, monitor residual drift by crop/state, never auto-apply fertiliser advice.")
add("P", "Improve with more data?",
    "District weather, irrigation, plot soil, satellite NDVI, crop-specific models, spatial CV.")
add("P", "Uncertainty?",
    "Not quantified yet; future: quantile regression, ensembles variance, conformal prediction.")
add("P", "Unrealistic yields?",
    "Clip/flag outside agronomic bounds; investigate crop unit issues (we already cap >100 t/ha).")
add("P", "Fertiliser recommendation?",
    "No—this is yield prediction, not causal optimisation or recommendation.")
add("P", "Validate another state?",
    "Hold out that state entirely during training and measure MAE/RMSE there.")
add("P", "Future seasons?",
    "Retrain with newest years; keep a rolling chronological test.")
add("P", "Prediction vs recommendation?",
    "Prediction estimates yield under inputs; recommendation suggests actions—needs causal/decision framework.")
add("P", "Satellite value?",
    "NDVI/remote sensing can add within-season biomass signal missing from annual tables.")
add("P", "Biggest project limitation?",
    "Coarse weather/soil geography and multi-crop pooling.")
add("P", "If real-world fails?",
    "Error analysis by crop/region, recalibrate, add features, fall back to stronger local baselines.")
add("P", "Why trust the model?",
    "Transparent data lineage, leakage controls, multi-model agreement, and honest reporting of limits—not blind trust.")
add("P", "Next phase?",
    "Crop-wise CatBoost/hybrid, district climate, SHAP, uncertainty, optional API demo.")
add("P", "Difference AI vs ML vs DL here?",
    "AI broad goal; ML is learning from data (all models); DL is neural nets (MLP/TabNet).")
add("P", "What did you personally implement?",
    "Data joins, sklearn baselines, MLP/TabNet/CatBoost experiments, chronological OOF hybrid, evaluation artifacts.")
add("P", "Fair comparison condition?",
    "Same modeling table, same target definition, same ≥2016 test records.")
add("P", "Why report both Weighted and Ridge?",
    "OOF selected Weighted for deployment; Ridge was slightly better on test RMSE/R²—both disclosed.")

assert len(QA) >= 100, len(QA)
