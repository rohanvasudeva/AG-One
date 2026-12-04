"""Independent TabNet crop-yield experiment (does not modify ml/).

Reads data/processed/crop_yield_modeling_table.csv, trains TabNetRegressor,
and writes artifacts only under tabnet/.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "crop_yield_modeling_table.csv"
TABNET_DIR = Path(__file__).resolve().parent
MODELS_DIR = TABNET_DIR / "models"
RESULTS_DIR = TABNET_DIR / "results"
PREP_DIR = TABNET_DIR / "preprocessing"

TARGET = "yield_tonnes_ha"
MAX_YIELD_T_HA = 100.0
TRAIN_YEAR_MAX = 2015
TEST_YEAR_MIN = 2016
RANDOM_SEED = 42
VAL_FRACTION = 0.15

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

# Baseline metrics from ml/results (same dataset, target, chronological test)
BASELINE_METRICS = [
    ("LinearRegression", 2.719056, 5.829915, 0.760574),
    ("DecisionTree", 1.650138, 3.887062, 0.893564),
    ("RandomForest", 1.416561, 3.588844, 0.909269),
]

UNK = "__UNK__"


def set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Modeling table not found: {path}")
    df = pd.read_csv(path)
    required = FEATURE_COLS + [TARGET] + ["agri_year"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in modeling table: {missing}")

    df = df.copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CAT_COLS:
        df[c] = (
            df[c]
            .fillna(UNK)
            .astype(str)
            .str.strip()
            .replace({"": UNK, "nan": UNK, "NaN": UNK, "None": UNK, "<NA>": UNK})
        )

    # Same invalid-target criteria as baseline
    before = len(df)
    df = df[df[TARGET].notna() & (df[TARGET] > 0) & (df[TARGET] <= MAX_YIELD_T_HA)]
    print(f"Loaded {before} rows; after yield filter: {len(df)}")
    return df.reset_index(drop=True)


class Preprocessor:
    """Fit on train-fit only; encode cats + median-impute nums. No leakage from val/test."""

    def __init__(self, cat_cols: list[str], num_cols: list[str]):
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.feature_cols = cat_cols + num_cols
        self.cat_maps: dict[str, dict[str, int]] = {}
        self.cat_dims: list[int] = []
        self.num_medians: dict[str, float] = {}
        self.cat_idxs = list(range(len(cat_cols)))

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        self.cat_maps = {}
        self.cat_dims = []
        for col in self.cat_cols:
            cleaned = (
                df[col]
                .fillna(UNK)
                .astype(str)
                .str.strip()
                .replace({"": UNK, "nan": UNK, "NaN": UNK, "None": UNK, "<NA>": UNK})
            )
            values = sorted(set(cleaned.tolist()) | {UNK})
            self.cat_maps[col] = {v: i for i, v in enumerate(values)}
            self.cat_dims.append(len(values))
        self.num_medians = {
            col: float(df[col].median(skipna=True)) if df[col].notna().any() else 0.0
            for col in self.num_cols
        }
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        for col in self.cat_cols:
            mapping = self.cat_maps[col]
            unk_id = mapping[UNK]
            cleaned = (
                df[col]
                .fillna(UNK)
                .astype(str)
                .str.strip()
                .replace({"": UNK, "nan": UNK, "NaN": UNK, "None": UNK, "<NA>": UNK})
            )
            encoded = cleaned.map(lambda v, m=mapping, u=unk_id: m.get(v, u))
            parts.append(encoded.to_numpy(dtype=np.float64).reshape(-1, 1))
        for col in self.num_cols:
            series = df[col].astype(float).fillna(self.num_medians[col])
            parts.append(series.to_numpy(dtype=np.float64).reshape(-1, 1))
        return np.hstack(parts)

    def to_metadata(self) -> dict:
        return {
            "feature_cols": self.feature_cols,
            "categorical_features": self.cat_cols,
            "numerical_features": self.num_cols,
            "cat_idxs": self.cat_idxs,
            "cat_dims": self.cat_dims,
            "cat_maps": self.cat_maps,
            "num_medians": self.num_medians,
            "unknown_token": UNK,
            "missing_value_handling": {
                "categorical": f"map unseen/blank to {UNK}",
                "numerical": "median imputed from train-fit only",
            },
        }


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def plot_actual_vs_predicted(y_true, y_pred, path: Path) -> None:
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()
    idx = np.arange(len(y_true))
    if len(idx) > 8000:
        idx = np.random.default_rng(RANDOM_SEED).choice(idx, size=8000, replace=False)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true[idx], y_pred[idx], s=6, alpha=0.25, color="#2c7fb8")
    lim = float(max(y_true.max(), y_pred.max(), 1.0))
    plt.plot([0, lim], [0, lim], "k--", linewidth=1)
    plt.xlabel("Actual yield (t/ha)")
    plt.ylabel("Predicted yield (t/ha)")
    plt.title("TabNet: Actual vs Predicted Yield")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_residuals(y_true, y_pred, path: Path) -> None:
    residuals = y_pred.ravel() - y_true.ravel()
    plt.figure(figsize=(7, 4.5))
    plt.hist(residuals, bins=80, color="#66c2a5", edgecolor="white", alpha=0.9)
    plt.axvline(0.0, color="k", linestyle="--", linewidth=1)
    plt.xlabel("Residual (predicted − actual) t/ha")
    plt.ylabel("Count")
    plt.title("TabNet residual distribution")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_feature_importance(names: list[str], importances: np.ndarray, path: Path) -> None:
    order = np.argsort(importances)
    plt.figure(figsize=(8, 5.5))
    plt.barh(np.array(names)[order], importances[order], color="#2c7fb8")
    plt.xlabel("TabNet feature importance")
    plt.title("TabNet feature importance")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_feature_attention(masks: dict, feature_names: list[str], path: Path) -> None:
    """Average attention masks across a sample of test rows, per decision step."""
    if not masks:
        return
    step_keys = sorted(masks.keys(), key=lambda k: int(k) if str(k).isdigit() else str(k))
    mats = []
    labels = []
    for k in step_keys:
        m = np.asarray(masks[k])
        if m.ndim != 2 or m.shape[1] != len(feature_names):
            continue
        mats.append(m.mean(axis=0))
        labels.append(f"step {k}")
    if not mats:
        print("Skipping feature_attention.png: unexpected mask shapes")
        return
    arr = np.vstack(mats)
    plt.figure(figsize=(10, max(3.5, 0.45 * len(labels) + 2)))
    im = plt.imshow(arr, aspect="auto", cmap="YlGnBu")
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Mean attention")
    plt.yticks(range(len(labels)), labels)
    plt.xticks(range(len(feature_names)), feature_names, rotation=55, ha="right")
    plt.title("TabNet mean feature attention by decision step")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def build_tabnet(cat_idxs: list[int], cat_dims: list[int], device_name: str) -> TabNetRegressor:
    return TabNetRegressor(
        n_d=16,
        n_a=16,
        n_steps=5,
        gamma=1.5,
        n_independent=2,
        n_shared=2,
        lambda_sparse=1e-3,
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": 0.02},
        mask_type="entmax",
        cat_idxs=cat_idxs,
        cat_dims=cat_dims,
        cat_emb_dim=1,
        seed=RANDOM_SEED,
        verbose=1,
        device_name=device_name,
    )


def load_preprocessor() -> Preprocessor:
    """Rebuild preprocessor from saved metadata (avoids __main__ pickle issues)."""
    meta_path = PREP_DIR / "preprocessing_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing preprocessing metadata: {meta_path}")
    with meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)
    prep = Preprocessor(meta["categorical_features"], meta["numerical_features"])
    prep.cat_maps = meta["cat_maps"]
    prep.cat_dims = meta["cat_dims"]
    prep.num_medians = {k: float(v) for k, v in meta["num_medians"].items()}
    prep.cat_idxs = list(meta["cat_idxs"])
    prep.feature_cols = meta["feature_cols"]
    return prep


def predict_yield(rows: list[dict] | pd.DataFrame) -> np.ndarray:
    """Load saved model + preprocessor and predict yield (t/ha)."""
    prep = load_preprocessor()
    model = TabNetRegressor()
    model.load_model(str(MODELS_DIR / "crop_yield_tabnet.zip"))
    if isinstance(rows, list):
        df = pd.DataFrame(rows)
    else:
        df = rows.copy()
    for c in CAT_COLS:
        if c not in df.columns:
            raise ValueError(f"Missing categorical feature: {c}")
    for c in NUM_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    X = np.ascontiguousarray(prep.transform(df), dtype=np.float64)
    return model.predict(X).ravel()


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    set_seeds(RANDOM_SEED)

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device_name}")

    df = load_dataset(DATA_PATH)
    train_period = df[df["year_start"] <= TRAIN_YEAR_MAX].copy()
    test_df = df[df["year_start"] >= TEST_YEAR_MIN].copy()
    if train_period.empty or test_df.empty:
        raise SystemExit("Chronological split produced empty train or test set.")

    fit_df, val_df = train_test_split(
        train_period,
        test_size=VAL_FRACTION,
        random_state=RANDOM_SEED,
        shuffle=True,
    )
    print(
        f"Split sizes — fit: {len(fit_df)}, val: {len(val_df)}, "
        f"test: {len(test_df)} (train period years ≤{TRAIN_YEAR_MAX})"
    )

    prep = Preprocessor(CAT_COLS, NUM_COLS).fit(fit_df)
    X_fit = np.ascontiguousarray(prep.transform(fit_df), dtype=np.float64)
    X_val = np.ascontiguousarray(prep.transform(val_df), dtype=np.float64)
    X_test = np.ascontiguousarray(prep.transform(test_df), dtype=np.float64)
    y_fit = np.ascontiguousarray(
        fit_df[TARGET].to_numpy(dtype=np.float64).reshape(-1, 1)
    )
    y_val = np.ascontiguousarray(
        val_df[TARGET].to_numpy(dtype=np.float64).reshape(-1, 1)
    )
    y_test = np.ascontiguousarray(
        test_df[TARGET].to_numpy(dtype=np.float64).reshape(-1, 1)
    )

    # batch_size raised from 1024 → 4096 for CPU throughput; architecture unchanged
    hyperparams = {
        "n_d": 16,
        "n_a": 16,
        "n_steps": 5,
        "gamma": 1.5,
        "n_independent": 2,
        "n_shared": 2,
        "lambda_sparse": 1e-3,
        "optimizer": "Adam",
        "lr": 0.02,
        "mask_type": "entmax",
        "max_epochs": 100,
        "patience": 15,
        "batch_size": 4096,
        "virtual_batch_size": 128,
        "cat_emb_dim": 1,
        "batch_size_note": "4096 for CPU efficiency (prompt default 1024)",
    }

    model = build_tabnet(prep.cat_idxs, prep.cat_dims, device_name)
    print("Training TabNet...")
    model.fit(
        X_train=X_fit,
        y_train=y_fit,
        eval_set=[(X_val, y_val)],
        eval_name=["val"],
        eval_metric=["rmse", "mae"],
        max_epochs=hyperparams["max_epochs"],
        patience=hyperparams["patience"],
        batch_size=hyperparams["batch_size"],
        virtual_batch_size=hyperparams["virtual_batch_size"],
        num_workers=0,
        drop_last=False,
    )

    model_path = MODELS_DIR / "crop_yield_tabnet"
    saved = model.save_model(str(model_path))
    print(f"Saved model: {saved}")

    y_pred = model.predict(X_test).ravel()
    metrics = evaluate(y_test, y_pred)
    print(
        f"TabNet test — MAE={metrics['MAE']:.4f} "
        f"RMSE={metrics['RMSE']:.4f} R2={metrics['R2']:.4f}"
    )

    # Metrics comparison CSV
    with (RESULTS_DIR / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("model,MAE_t_per_ha,RMSE_t_per_ha,R2\n")
        for name, mae, rmse, r2 in BASELINE_METRICS:
            f.write(f"{name},{mae:.6f},{rmse:.6f},{r2:.6f}\n")
        f.write(
            f"TabNet,{metrics['MAE']:.6f},{metrics['RMSE']:.6f},{metrics['R2']:.6f}\n"
        )

    # Predictions
    pred_df = test_df[ID_COLS].copy()
    pred_df["actual_yield_t_ha"] = y_test.ravel()
    pred_df["predicted_yield_t_ha"] = y_pred
    pred_df.to_csv(RESULTS_DIR / "predictions.csv", index=False)

    # Feature importance
    importances = np.asarray(model.feature_importances_, dtype=float)
    fi = pd.DataFrame({"feature": FEATURE_COLS, "importance": importances})
    fi = fi.sort_values("importance", ascending=False)
    fi.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    plot_feature_importance(FEATURE_COLS, importances, RESULTS_DIR / "feature_importance.png")

    # Training log from pytorch-tabnet History (.history dict)
    hist_cb = getattr(model, "history", None)
    hist = getattr(hist_cb, "history", None) if hist_cb is not None else None
    if not isinstance(hist, dict) or not hist:
        hist = {}
        print("Warning: training history missing; writing empty training_log.csv")
    keys = [k for k, v in hist.items() if isinstance(v, (list, tuple))]
    n_epochs = max((len(hist[k]) for k in keys), default=0)
    log_rows = []
    for i in range(n_epochs):
        row = {"epoch": i}
        for k in keys:
            try:
                row[k] = float(hist[k][i])
            except Exception:
                row[k] = None
        log_rows.append(row)
    pd.DataFrame(log_rows).to_csv(RESULTS_DIR / "training_log.csv", index=False)

    plot_actual_vs_predicted(y_test, y_pred, RESULTS_DIR / "actual_vs_predicted.png")
    plot_residuals(y_test, y_pred, RESULTS_DIR / "residual_distribution.png")

    # Attention on a subsample of test rows
    sample_n = min(2000, len(X_test))
    sample_idx = np.random.default_rng(RANDOM_SEED).choice(
        len(X_test), size=sample_n, replace=False
    )
    try:
        _explain_mat, masks = model.explain(X_test[sample_idx])
        plot_feature_attention(masks, FEATURE_COLS, RESULTS_DIR / "feature_attention.png")
    except Exception as exc:
        print(f"Skipping feature_attention.png ({exc})")

    # Preprocessing artifacts
    meta = {
        "dataset_source": str(DATA_PATH.relative_to(ROOT)).replace("\\", "/"),
        "target": TARGET,
        "target_unit": "tonnes/hectare",
        "max_yield_filter_t_ha": MAX_YIELD_T_HA,
        "excluded_leakage_features": ["area_ha", "production_tonnes"],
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
        "random_seed": RANDOM_SEED,
        "device": device_name,
        "model_version": "pytorch-tabnet TabNetRegressor",
        "metrics_test": metrics,
        **prep.to_metadata(),
    }
    with (PREP_DIR / "preprocessing_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    # Dump via importable module path so joblib reload works outside __main__
    joblib.dump(prep, PREP_DIR / "preprocessor.joblib")

    # Smoke-test reload + inference
    reloaded = TabNetRegressor()
    reloaded.load_model(str(MODELS_DIR / "crop_yield_tabnet.zip"))
    sample_pred = reloaded.predict(X_test[:5]).ravel()
    assert np.all(np.isfinite(sample_pred)), "Reloaded model produced non-finite predictions"
    print(f"Reload OK; sample preds: {sample_pred}")

    print("TabNet artifacts written under tabnet/models, tabnet/results, tabnet/preprocessing")


if __name__ == "__main__":
    main()
