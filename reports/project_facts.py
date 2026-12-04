"""Verified AG-One project facts for report generation (no fabricated metrics)."""

from datetime import date

PROJECT_TITLE = "Crop Yield Prediction Using Machine Learning and Deep Learning"
DOMAIN = "Agriculture / Artificial Intelligence / Machine Learning"
REPORT_DATE = date.today().isoformat()

MODELING_TABLE = "data/processed/crop_yield_modeling_table.csv"
N_ROWS = 318802
N_TRAIN = 247398
N_TEST = 71404
TRAIN_YEAR_MAX = 2015
TEST_YEAR_MIN = 2016
TARGET = "yield_tonnes_ha"
TARGET_UNIT = "tonnes/hectare"
MAX_YIELD = 100.0

CAT_FEATURES = ["state", "district", "crop", "season"]
NUM_FEATURES = [
    "year_start",
    "weather_t_mean_c",
    "weather_t_max_c",
    "weather_t_min_c",
    "weather_rh_pct",
    "weather_precip_mm",
    "weather_monsoon_precip_mm",
    "weather_wind_m_s",
    "fertilizer_npk_thousand_tonnes",
    "soil_ph_median",
    "soil_oc_pct_median",
    "soil_n_kg_ha_median",
    "soil_p_kg_ha_median",
    "soil_k_kg_ha_median",
]
EXCLUDED_LEAKAGE = ["area_ha", "production_tonnes"]

# Canonical verified test metrics (from experiment CSVs)
# Baseline/ml, mlp, tabnet, catboost originals; hybrid from hybrid/results/metrics.csv
METRICS = [
    ("Linear Regression", 2.719056, 5.829915, 0.760574, "ml"),
    ("Decision Tree", 1.650138, 3.887062, 0.893564, "ml"),
    ("Random Forest", 1.416561, 3.588844, 0.909269, "ml"),
    ("MLP", 1.321058, 3.637178, 0.906808, "mlp"),
    ("TabNet", 1.678786, 4.138568, 0.879344, "tabnet"),
    ("CatBoost", 1.312624, 3.545397, 0.911452, "catboost"),
    ("Hybrid — Simple Mean", 1.325678, 3.501515, 0.913631, "hybrid"),
    ("Hybrid — Weighted Average", 1.265848, 3.468003, 0.915276, "hybrid"),
    ("Hybrid — Ridge Stacking", 1.264506, 3.420261, 0.917593, "hybrid"),
]

# Join rates from ml run_summary
WEATHER_MATCH = 0.9968
FERT_MATCH = 0.3708
SOIL_MATCH = 0.9898
MOA_ROWS = 319817

# Hybrid meta
HYBRID_OOF_N = 90643
HYBRID_SELECTED = "weighted"
HYBRID_WEIGHTS = {"mlp": 0.60, "tabnet": 0.00, "catboost": 0.40}
HYBRID_RIDGE_COEF = {"mlp": 0.1715, "tabnet": 0.0030, "catboost": 0.8613}
HYBRID_RIDGE_ALPHA = 10.0
HYBRID_RIDGE_INTERCEPT = -0.0142

# Feature importance highlights
RF_TOP = ["crop_* (~80%)", "state_*", "soil_n", "weather_t_min", "weather_t_max"]
CATBOOST_TOP = ["crop", "season", "soil_ph", "soil_p", "weather_t_min", "state"]
MLP_PERM_TOP = ["crop_*", "state_*", "fertilizer_npk", "monsoon_precip", "season_*"]
TABNET_TOP = ["crop", "season", "weather_rh", "soil_k", "monsoon_precip"]

DATASETS = [
    ("MoA District APY", "MoA/DES", "District APY 1997–2020", "Target + crop/location/time"),
    ("NASA POWER weather", "NASA POWER", "State capitals daily 1997–2024", "T/RH/precip/wind → state–year"),
    ("RBI Fertilizer Table 89", "RBI ← MoA", "State NPK (sparse pre-2013)", "Fertiliser feature"),
    ("SHC soil summaries", "MoA SHC / Zenodo", "State medians NPK/pH/OC", "Static soil features"),
    ("IMD rainfall", "IMD / data.gov.in", "Subdivision 1901–2015", "Collected; not joined (geo mismatch)"),
    ("PPQS pesticides", "PPQS", "State demand/consumption", "Collected; not joined"),
    ("Irrigation (WB)", "World Bank", "National % series", "Collected; not joined (national only)"),
    ("Market prices", "Agmarknet/UPAg", "Prices / MSP", "Collected; not used for yield target"),
]

HYPER = {
    "Linear Regression": [("sklearn default", "—", "OLS baseline")],
    "Decision Tree": [
        ("max_depth", "12", "Limit tree complexity"),
        ("min_samples_leaf", "50", "Reduce overfitting"),
        ("random_state", "42", "Reproducibility"),
    ],
    "Random Forest": [
        ("n_estimators", "100", "Number of trees"),
        ("max_depth", "16", "Tree depth cap"),
        ("min_samples_leaf", "20", "Leaf size"),
        ("n_jobs", "-1", "Parallel fit"),
        ("random_state", "42", "Reproducibility"),
    ],
    "MLP": [
        ("hidden_layers", "[512,256,128,64]", "Network width"),
        ("dropout", "[0.30,0.25,0.15]", "Regularization"),
        ("optimizer", "Adam lr=0.001", "Optimization"),
        ("weight_decay", "1e-5", "L2"),
        ("batch_size", "512", "Mini-batch"),
        ("max_epochs", "200", "Cap"),
        ("patience", "20", "Early stopping on val MAE"),
        ("loss", "MSELoss", "Regression loss"),
    ],
    "TabNet": [
        ("n_d / n_a", "16 / 16", "Decision / attention width"),
        ("n_steps", "5", "Decision steps"),
        ("gamma", "1.5", "Feature reuse"),
        ("lambda_sparse", "1e-3", "Sparse masks"),
        ("mask_type", "entmax", "Attention"),
        ("lr", "0.02 Adam", "Learning rate"),
        ("max_epochs", "100", "Cap"),
        ("patience", "15", "Early stopping"),
        ("batch_size", "4096", "CPU throughput"),
    ],
    "CatBoost": [
        ("iterations", "2000", "Boosting rounds"),
        ("learning_rate", "0.05", "Step size"),
        ("depth", "8", "Tree depth"),
        ("loss/eval", "RMSE", "Objective"),
        ("l2_leaf_reg", "5", "Regularization"),
        ("bootstrap_type", "Bayesian", "Sampling"),
        ("od_wait", "100", "Early stopping"),
        ("task_type", "GPU when available", "Hardware"),
    ],
    "Hybrid": [
        ("base models", "MLP, TabNet, CatBoost", "Diversity"),
        ("meta-learner", "Ridge alpha=10", "Stacking"),
        ("OOF folds", "4 expanding windows", "Leakage prevention"),
        ("selected method", "Weighted (OOF MAE)", "Deploy choice"),
        ("weights", "0.6 / 0.0 / 0.4", "MLP/TabNet/CatBoost"),
        ("OOF records", "90643", "Meta training size"),
    ],
}
