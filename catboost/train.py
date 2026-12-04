"""Independent CatBoost crop-yield experiment (does not modify ml/mlp/tabnet).

Reads data/processed/crop_yield_modeling_table.csv, trains CatBoostRegressor
with native categorical handling, writes artifacts only under catboost/.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "crop_yield_modeling_table.csv"
MLP_METRICS = ROOT / "mlp" / "results" / "metrics.csv"
TABNET_METRICS = ROOT / "tabnet" / "results" / "metrics.csv"
CB_DIR = Path(__file__).resolve().parent
MODELS_DIR = CB_DIR / "models"
RESULTS_DIR = CB_DIR / "results"
PREP_DIR = CB_DIR / "preprocessing"

TARGET = "yield_tonnes_ha"
MAX_YIELD_T_HA = 100.0
TRAIN_YEAR_MAX = 2015
TEST_YEAR_MIN = 2016
RANDOM_SEED = 42
VAL_FRACTION = 0.15
MIN_CROP_SAMPLES = 50
UNK = "__UNK__"

CAT_COLS = ["state", "district", "crop", "season"]
NUM_COLS = [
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
FEATURE_COLS = CAT_COLS + NUM_COLS
ID_COLS = ["state", "district", "crop", "season", "year_start", "agri_year"]

BASELINE_METRICS = [
    ("LinearRegression", 2.719056, 5.829915, 0.760574),
    ("DecisionTree", 1.650138, 3.887062, 0.893564),
    ("RandomForest", 1.416561, 3.588844, 0.909269),
]


def set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def clean_cat(series: pd.Series) -> pd.Series:
    return (
        series.fillna(UNK)
        .astype(str)
        .str.strip()
        .replace({"": UNK, "nan": UNK, "NaN": UNK, "None": UNK, "<NA>": UNK})
    )


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Modeling table not found: {path}")
    df = pd.read_csv(path)
    required = FEATURE_COLS + [TARGET, "agri_year"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CAT_COLS:
        df[c] = clean_cat(df[c])

    before = len(df)
    df = df[df[TARGET].notna() & (df[TARGET] > 0) & (df[TARGET] <= MAX_YIELD_T_HA)]
    print(f"Loaded {before} rows; after yield filter: {len(df)}")
    return df.reset_index(drop=True)


def prepare_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X = df[FEATURE_COLS].copy()
    for c in CAT_COLS:
        X[c] = clean_cat(X[c])
    for c in NUM_COLS:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    y = df[TARGET].to_numpy(dtype=np.float64)
    return X, y


def load_comparison_rows() -> list[tuple[str, float, float, float]]:
    rows = list(BASELINE_METRICS)
    for label, path in (("TabNet", TABNET_METRICS), ("MLP", MLP_METRICS)):
        if not path.exists():
            continue
        df = pd.read_csv(path)
        hit = df[df["model"] == label]
        if not hit.empty:
            r = hit.iloc[0]
            rows.append(
                (
                    label,
                    float(r["MAE_t_per_ha"]),
                    float(r["RMSE_t_per_ha"]),
                    float(r["R2"]),
                )
            )
    # Prefer MLP metrics file which already includes TabNet if available
    if MLP_METRICS.exists():
        df = pd.read_csv(MLP_METRICS)
        rebuilt = []
        for name in [
            "LinearRegression",
            "DecisionTree",
            "RandomForest",
            "TabNet",
            "MLP",
        ]:
            hit = df[df["model"] == name]
            if not hit.empty:
                r = hit.iloc[0]
                rebuilt.append(
                    (
                        name,
                        float(r["MAE_t_per_ha"]),
                        float(r["RMSE_t_per_ha"]),
                        float(r["R2"]),
                    )
                )
        if rebuilt:
            return rebuilt
    return rows


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def plot_actual_vs_predicted(y_true, y_pred, path: Path) -> None:
    idx = np.arange(len(y_true))
    if len(idx) > 8000:
        idx = np.random.default_rng(RANDOM_SEED).choice(idx, size=8000, replace=False)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true[idx], y_pred[idx], s=6, alpha=0.25, color="#2c7fb8")
    lim = float(max(y_true.max(), y_pred.max(), 1.0))
    plt.plot([0, lim], [0, lim], "k--", linewidth=1)
    plt.xlabel("Actual yield (t/ha)")
    plt.ylabel("Predicted yield (t/ha)")
    plt.title("CatBoost: Actual vs Predicted Yield")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_residuals(y_true, y_pred, path: Path) -> None:
    residuals = y_pred - y_true
    plt.figure(figsize=(7, 4.5))
    plt.hist(residuals, bins=80, color="#66c2a5", edgecolor="white", alpha=0.9)
    plt.axvline(0.0, color="k", linestyle="--", linewidth=1)
    plt.xlabel("Residual (predicted − actual) t/ha")
    plt.ylabel("Count")
    plt.title("CatBoost residual distribution")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_feature_importance(fi: pd.DataFrame, path: Path, top_n: int = 20) -> None:
    top = fi.head(top_n).iloc[::-1]
    plt.figure(figsize=(8, 5.5))
    plt.barh(top["feature"], top["importance"], color="#2c7fb8")
    plt.xlabel("PredictionValuesChange importance")
    plt.title("CatBoost feature importance")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_error_by_crop(crop_metrics: pd.DataFrame, path: Path, top_n: int = 20) -> None:
    top = crop_metrics.head(top_n).iloc[::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(top["crop"], top["MAE"], color="#fc8d62")
    plt.xlabel("MAE (t/ha)")
    plt.title(f"CatBoost MAE by crop (top {top_n} by sample count)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def crop_wise_metrics(
    crops: pd.Series, y_true: np.ndarray, y_pred: np.ndarray, min_n: int = MIN_CROP_SAMPLES
) -> pd.DataFrame:
    rows = []
    for crop, idx in crops.groupby(crops).groups.items():
        idx = list(idx)
        if len(idx) < min_n:
            continue
        yt = y_true[idx]
        yp = y_pred[idx]
        # R² can be unstable for narrow yield ranges; still report if n>=min_n
        try:
            r2 = float(r2_score(yt, yp))
        except Exception:
            r2 = float("nan")
        rows.append(
            {
                "crop": crop,
                "n_test": len(idx),
                "MAE": float(mean_absolute_error(yt, yp)),
                "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
                "R2": r2,
                "actual_mean": float(np.mean(yt)),
                "pred_mean": float(np.mean(yp)),
            }
        )
    out = pd.DataFrame(rows).sort_values("n_test", ascending=False)
    return out


def extract_training_log(model: CatBoostRegressor) -> pd.DataFrame:
    """Parse CatBoost evals_result_ into a flat CSV."""
    evals = getattr(model, "get_evals_result", lambda: {})()
    if not evals:
        return pd.DataFrame(columns=["iteration", "learn_RMSE", "validation_RMSE"])
    # Typical keys: learn / validation
    learn = evals.get("learn", {})
    valid = evals.get("validation", {})
    # Metric name may be RMSE
    learn_rmse = learn.get("RMSE") or next(iter(learn.values()), [])
    valid_rmse = valid.get("RMSE") or next(iter(valid.values()), [])
    n = max(len(learn_rmse), len(valid_rmse))
    rows = []
    for i in range(n):
        rows.append(
            {
                "iteration": i,
                "learn_RMSE": float(learn_rmse[i]) if i < len(learn_rmse) else None,
                "validation_RMSE": float(valid_rmse[i]) if i < len(valid_rmse) else None,
            }
        )
    return pd.DataFrame(rows)


def predict_yield(rows: list[dict] | pd.DataFrame) -> np.ndarray:
    """Load saved CatBoost model and predict yield (t/ha)."""
    meta_path = PREP_DIR / "preprocessing_metadata.json"
    with meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)
    feature_cols = meta["feature_cols"]
    cat_cols = meta["categorical_features"]

    model = CatBoostRegressor()
    model.load_model(str(MODELS_DIR / "crop_yield_catboost.cbm"))

    if isinstance(rows, list):
        df = pd.DataFrame(rows)
    else:
        df = rows.copy()

    for c in cat_cols:
        if c not in df.columns:
            raise ValueError(f"Missing categorical feature: {c}")
        df[c] = clean_cat(df[c])
    for c in meta["numerical_features"]:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")

    X = df[feature_cols]
    return model.predict(X).astype(float)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    set_seeds(RANDOM_SEED)

    df = load_dataset(DATA_PATH)
    train_period = df[df["year_start"] <= TRAIN_YEAR_MAX].copy()
    test_df = df[df["year_start"] >= TEST_YEAR_MIN].copy()
    if train_period.empty or test_df.empty:
        raise SystemExit("Chronological split produced empty train or test set.")

    fit_df, val_df = train_test_split(
        train_period, test_size=VAL_FRACTION, random_state=RANDOM_SEED, shuffle=True
    )
    print(f"Split — fit: {len(fit_df)}, val: {len(val_df)}, test: {len(test_df)}")

    X_fit, y_fit = prepare_xy(fit_df)
    X_val, y_val = prepare_xy(val_df)
    X_test, y_test = prepare_xy(test_df)

    cat_features = CAT_COLS  # names; CatBoost accepts names with Pool/DataFrame
    print(f"Categorical features: {cat_features}")

    # Prefer CPU; GPU only if CatBoost reports it available without forcing
    task_type = "CPU"
    devices = None
    try:
        from catboost.utils import get_gpu_device_count

        if get_gpu_device_count() > 0:
            task_type = "GPU"
    except Exception:
        task_type = "CPU"
    print(f"Device / task_type: {task_type}")

    hyperparams = {
        "iterations": 2000,
        "learning_rate": 0.05,
        "depth": 8,
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "random_seed": RANDOM_SEED,
        "l2_leaf_reg": 5,
        "random_strength": 1,
        "bootstrap_type": "Bayesian",
        "verbose": 100,
        "od_type": "Iter",
        "od_wait": 100,
        "use_best_model": True,
        "task_type": task_type,
        "allow_writing_files": False,
    }

    train_pool = Pool(X_fit, y_fit, cat_features=cat_features)
    val_pool = Pool(X_val, y_val, cat_features=cat_features)
    test_pool = Pool(X_test, y_test, cat_features=cat_features)

    model = CatBoostRegressor(**hyperparams)
    print("Training CatBoost...")
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    model_path = MODELS_DIR / "crop_yield_catboost.cbm"
    model.save_model(str(model_path))
    print(f"Saved model: {model_path}")
    print(f"Best iteration: {model.get_best_iteration()}")

    y_pred = model.predict(test_pool).astype(float)
    metrics = evaluate(y_test, y_pred)
    print(
        f"CatBoost test — MAE={metrics['MAE']:.4f} "
        f"RMSE={metrics['RMSE']:.4f} R2={metrics['R2']:.4f}"
    )

    # Metrics comparison
    cmp_rows = load_comparison_rows()
    with (RESULTS_DIR / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("model,MAE_t_per_ha,RMSE_t_per_ha,R2\n")
        for name, mae, rmse, r2 in cmp_rows:
            f.write(f"{name},{mae:.6f},{rmse:.6f},{r2:.6f}\n")
        f.write(
            f"CatBoost,{metrics['MAE']:.6f},{metrics['RMSE']:.6f},{metrics['R2']:.6f}\n"
        )

    pred_df = test_df[ID_COLS].copy()
    pred_df["actual_yield_t_ha"] = y_test
    pred_df["predicted_yield_t_ha"] = y_pred
    pred_df.to_csv(RESULTS_DIR / "predictions.csv", index=False)

    # Feature importance
    importances = model.get_feature_importance(type="PredictionValuesChange")
    fi = pd.DataFrame({"feature": FEATURE_COLS, "importance": importances})
    fi = fi.sort_values("importance", ascending=False)
    fi.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    # Training log
    log_df = extract_training_log(model)
    log_df.to_csv(RESULTS_DIR / "training_log.csv", index=False)

    # Crop-wise
    crop_df = crop_wise_metrics(test_df["crop"].reset_index(drop=True), y_test, y_pred)
    crop_df.to_csv(RESULTS_DIR / "crop_wise_metrics.csv", index=False)

    plot_actual_vs_predicted(y_test, y_pred, RESULTS_DIR / "actual_vs_predicted.png")
    plot_residuals(y_test, y_pred, RESULTS_DIR / "residual_distribution.png")
    plot_feature_importance(fi, RESULTS_DIR / "feature_importance.png")
    plot_error_by_crop(crop_df, RESULTS_DIR / "prediction_error_by_crop.png")

    meta = {
        "dataset_source": str(DATA_PATH.relative_to(ROOT)).replace("\\", "/"),
        "target": TARGET,
        "target_unit": "tonnes/hectare",
        "max_yield_filter_t_ha": MAX_YIELD_T_HA,
        "excluded_leakage_features": ["area_ha", "production_tonnes"],
        "feature_cols": FEATURE_COLS,
        "categorical_features": CAT_COLS,
        "numerical_features": NUM_COLS,
        "missing_value_handling": {
            "categorical": f"filled/blank → {UNK}; CatBoost native cat handling",
            "numerical": "left as NaN; CatBoost handles missing floats",
        },
        "n_rows_total": int(len(df)),
        "n_fit": int(len(fit_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "train_year_max": TRAIN_YEAR_MAX,
        "test_year_min": TEST_YEAR_MIN,
        "validation": {
            "source": "random subset of training-period rows only",
            "fraction": VAL_FRACTION,
            "random_seed": RANDOM_SEED,
        },
        "hyperparameters": hyperparams,
        "best_iteration": int(model.get_best_iteration() or -1),
        "random_seed": RANDOM_SEED,
        "task_type": task_type,
        "model_version": "CatBoostRegressor",
        "metrics_test": metrics,
        "min_crop_samples_for_crop_wise": MIN_CROP_SAMPLES,
    }
    with (PREP_DIR / "preprocessing_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Reload + inference smoke test
    reloaded = CatBoostRegressor()
    reloaded.load_model(str(model_path))
    sample_pred = predict_yield(
        [
            {
                "state": "Maharashtra",
                "district": "PUNE",
                "crop": "Rice",
                "season": "Kharif",
                "year_start": 2018,
                "weather_t_mean_c": 26,
                "weather_t_max_c": 34,
                "weather_t_min_c": 18,
                "weather_rh_pct": 65,
                "weather_precip_mm": 900,
                "weather_monsoon_precip_mm": 700,
                "weather_wind_m_s": 2.5,
                "fertilizer_npk_thousand_tonnes": 150,
                "soil_ph_median": 7.0,
                "soil_oc_pct_median": 0.6,
                "soil_n_kg_ha_median": 280,
                "soil_p_kg_ha_median": 25,
                "soil_k_kg_ha_median": 180,
            }
        ]
    )
    assert np.isfinite(sample_pred).all(), "Non-finite prediction from reloaded model"
    print(f"Reload OK; sample pred={float(sample_pred[0]):.4f} t/ha")
    print("CatBoost artifacts written under catboost/models, results, preprocessing")


if __name__ == "__main__":
    main()
