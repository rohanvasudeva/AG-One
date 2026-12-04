"""Hybrid stacking ensemble: MLP + TabNet + CatBoost → Ridge meta-learner.

Independent experiment under hybrid/. Does not modify ml/mlp/tabnet/catboost.
Uses chronological expanding-window OOF to train the meta-learner without leakage.
Final test predictions use the existing production base models (pre-2016 trained).
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

# Local experiment folder catboost/ would shadow the PyPI package — prefer site-packages.
_ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if Path(p).resolve() != _ROOT.resolve()] + [str(_ROOT)]

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostRegressor, Pool
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

try:
    from hybrid.adapters import (
        CAT_COLS,
        NUM_COLS,
        CatBoostAdapter,
        MLPAdapter,
        TabNetAdapter,
        YieldMLP,
        clean_cat,
    )
except ImportError:  # script execution: py hybrid/train.py
    from adapters import (
        CAT_COLS,
        NUM_COLS,
        CatBoostAdapter,
        MLPAdapter,
        TabNetAdapter,
        YieldMLP,
        clean_cat,
    )

ROOT = Path(__file__).resolve().parents[1]
HYBRID = Path(__file__).resolve().parent
MODELS_DIR = HYBRID / "models"
RESULTS_DIR = HYBRID / "results"
PREP_DIR = HYBRID / "preprocessing"
CONFIG_PATH = HYBRID / "config.json"

TARGET = "yield_tonnes_ha"
MAX_YIELD = 100.0
ID_COLS = ["state", "district", "crop", "season", "year_start", "agri_year"]
FEATURE_COLS = CAT_COLS + NUM_COLS
UNK = "__UNK__"


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config() -> dict:
    with CONFIG_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def load_dataset(path: Path) -> pd.DataFrame:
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
    df = df[df[TARGET].notna() & (df[TARGET] > 0) & (df[TARGET] <= MAX_YIELD)]
    return df.reset_index(drop=True)


def evaluate(y_true, y_pred) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def load_prior_metrics() -> list[tuple[str, float, float, float]]:
    """Prefer catboost metrics.csv (has all models); fallback chain."""
    for path in [
        ROOT / "catboost" / "results" / "metrics.csv",
        ROOT / "mlp" / "results" / "metrics.csv",
        ROOT / "tabnet" / "results" / "metrics.csv",
        ROOT / "ml" / "results" / "model_metrics.csv",
    ]:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        col_map = {
            "MAE_t_per_ha": "MAE",
            "RMSE_t_per_ha": "RMSE",
            "R2": "R2",
        }
        rows = []
        for _, r in df.iterrows():
            name = str(r["model"])
            if name.startswith("Hybrid"):
                continue
            mae = float(r.get("MAE_t_per_ha", r.get("MAE", np.nan)))
            rmse = float(r.get("RMSE_t_per_ha", r.get("RMSE", np.nan)))
            r2 = float(r["R2"])
            rows.append((name, mae, rmse, r2))
        if rows:
            return rows
    return []


# ---------- Fold preprocessors (fit on fold train only) ----------
class FoldMLPPrep:
    def fit(self, df: pd.DataFrame) -> "FoldMLPPrep":
        self.onehot_cats = {}
        for col in ["state", "crop", "season"]:
            vals = sorted(set(clean_cat(df[col]).tolist()) | {UNK})
            self.onehot_cats[col] = vals
        dist = clean_cat(df["district"])
        counts = dist.value_counts(normalize=True)
        self.district_freq = {k: float(v) for k, v in counts.items()}
        self.district_default = float(1.0 / max(len(dist), 1))
        self.num_medians, self.num_means, self.num_stds = {}, {}, {}
        for col in NUM_COLS:
            s = df[col].astype(float)
            med = float(s.median(skipna=True)) if s.notna().any() else 0.0
            filled = s.fillna(med)
            std = float(filled.std(ddof=0)) or 1.0
            self.num_medians[col] = med
            self.num_means[col] = float(filled.mean())
            self.num_stds[col] = std
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        n = len(df)
        for col in ["state", "crop", "season"]:
            cats = self.onehot_cats[col]
            cleaned = clean_cat(df[col])
            mat = np.zeros((n, len(cats)), dtype=np.float64)
            index = {c: i for i, c in enumerate(cats)}
            unk_i = index[UNK]
            for i, val in enumerate(cleaned.tolist()):
                mat[i, index.get(val, unk_i)] = 1.0
            parts.append(mat)
        dist = clean_cat(df["district"])
        freq = np.array(
            [self.district_freq.get(v, self.district_default) for v in dist.tolist()],
            dtype=np.float64,
        ).reshape(-1, 1)
        parts.append(freq)
        for col in NUM_COLS:
            s = df[col].astype(float).fillna(self.num_medians[col]).to_numpy(dtype=np.float64)
            s = (s - self.num_means[col]) / self.num_stds[col]
            parts.append(s.reshape(-1, 1))
        return np.hstack(parts)


class FoldTabNetPrep:
    def fit(self, df: pd.DataFrame) -> "FoldTabNetPrep":
        self.cat_maps = {}
        self.cat_dims = []
        for col in CAT_COLS:
            vals = sorted(set(clean_cat(df[col]).tolist()) | {UNK})
            self.cat_maps[col] = {v: i for i, v in enumerate(vals)}
            self.cat_dims.append(len(vals))
        self.num_medians = {
            c: float(df[c].median(skipna=True)) if df[c].notna().any() else 0.0 for c in NUM_COLS
        }
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = []
        for col in CAT_COLS:
            mapping = self.cat_maps[col]
            unk_id = mapping[UNK]
            cleaned = clean_cat(df[col])
            encoded = cleaned.map(lambda v, m=mapping, u=unk_id: m.get(v, u))
            parts.append(encoded.to_numpy(dtype=np.float64).reshape(-1, 1))
        for col in NUM_COLS:
            s = df[col].astype(float).fillna(self.num_medians[col])
            parts.append(s.to_numpy(dtype=np.float64).reshape(-1, 1))
        return np.hstack(parts)


def train_mlp_fold(train_df, val_df, cfg: dict, device: torch.device) -> np.ndarray:
    prep = FoldMLPPrep().fit(train_df)
    X_tr = np.ascontiguousarray(prep.transform(train_df), dtype=np.float64)
    X_va = np.ascontiguousarray(prep.transform(val_df), dtype=np.float64)
    # Internal ES split from train
    idx = np.arange(len(X_tr))
    tr_i, es_i = train_test_split(idx, test_size=0.1, random_state=cfg["random_seed"])
    y = train_df[TARGET].to_numpy(dtype=np.float64)
    y_val_block = val_df[TARGET].to_numpy(dtype=np.float64)

    model = YieldMLP(X_tr.shape[1], [512, 256, 128, 64], [0.30, 0.25, 0.15]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["oof_mlp"]["lr"], weight_decay=1e-5)
    crit = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_tr[tr_i]).float(),
            torch.from_numpy(y[tr_i]).float().unsqueeze(1),
        ),
        batch_size=cfg["oof_mlp"]["batch_size"],
        shuffle=True,
    )
    X_es = torch.from_numpy(X_tr[es_i]).float().to(device)
    y_es = torch.from_numpy(y[es_i]).float().unsqueeze(1).to(device)

    best_mae, best_state, patience = float("inf"), None, cfg["oof_mlp"]["patience"]
    for _ in range(cfg["oof_mlp"]["max_epochs"]):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(X_es)
            mae = float(torch.mean(torch.abs(pred - y_es)).item())
        if mae < best_mae - 1e-6:
            best_mae = mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = cfg["oof_mlp"]["patience"]
        else:
            patience -= 1
            if patience <= 0:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        preds = []
        Xv = torch.from_numpy(X_va).float()
        for s in range(0, len(Xv), 4096):
            preds.append(model(Xv[s : s + 4096].to(device)).cpu().numpy())
    return np.vstack(preds).ravel()


def train_tabnet_fold(train_df, val_df, cfg: dict) -> np.ndarray:
    prep = FoldTabNetPrep().fit(train_df)
    X_all = prep.transform(train_df)
    y_all = train_df[TARGET].to_numpy(dtype=np.float64).reshape(-1, 1)
    idx = np.arange(len(X_all))
    tr_i, es_i = train_test_split(idx, test_size=0.1, random_state=cfg["random_seed"])
    X_tr = np.ascontiguousarray(X_all[tr_i], dtype=np.float64)
    y_tr = np.ascontiguousarray(y_all[tr_i], dtype=np.float64)
    X_es = np.ascontiguousarray(X_all[es_i], dtype=np.float64)
    y_es = np.ascontiguousarray(y_all[es_i], dtype=np.float64)
    X_va = np.ascontiguousarray(prep.transform(val_df), dtype=np.float64)

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    model = TabNetRegressor(
        n_d=16,
        n_a=16,
        n_steps=5,
        gamma=1.5,
        n_independent=2,
        n_shared=2,
        lambda_sparse=1e-3,
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": cfg["oof_tabnet"]["lr"]},
        mask_type="entmax",
        cat_idxs=list(range(4)),
        cat_dims=prep.cat_dims,
        cat_emb_dim=1,
        seed=cfg["random_seed"],
        verbose=0,
        device_name=device_name,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_es, y_es)],
        eval_name=["val"],
        eval_metric=["mae"],
        max_epochs=cfg["oof_tabnet"]["max_epochs"],
        patience=cfg["oof_tabnet"]["patience"],
        batch_size=cfg["oof_tabnet"]["batch_size"],
        virtual_batch_size=128,
        num_workers=0,
        drop_last=False,
    )
    return model.predict(X_va).ravel()


def train_catboost_fold(train_df, val_df, cfg: dict) -> np.ndarray:
    X_tr = train_df[FEATURE_COLS].copy()
    X_va = val_df[FEATURE_COLS].copy()
    for c in CAT_COLS:
        X_tr[c] = clean_cat(X_tr[c])
        X_va[c] = clean_cat(X_va[c])
    y_tr = train_df[TARGET].to_numpy(dtype=np.float64)

    # Internal ES from train
    tr_part, es_part = train_test_split(
        train_df, test_size=0.1, random_state=cfg["random_seed"]
    )
    X_fit = tr_part[FEATURE_COLS].copy()
    X_es = es_part[FEATURE_COLS].copy()
    for c in CAT_COLS:
        X_fit[c] = clean_cat(X_fit[c])
        X_es[c] = clean_cat(X_es[c])

    task_type = "CPU"
    try:
        from catboost.utils import get_gpu_device_count

        if get_gpu_device_count() > 0:
            task_type = "GPU"
    except Exception:
        pass

    model = CatBoostRegressor(
        iterations=cfg["oof_catboost"]["iterations"],
        learning_rate=cfg["oof_catboost"]["learning_rate"],
        depth=cfg["oof_catboost"]["depth"],
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=cfg["random_seed"],
        l2_leaf_reg=5,
        od_type="Iter",
        od_wait=cfg["oof_catboost"]["od_wait"],
        use_best_model=True,
        task_type=task_type,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(
        Pool(X_fit, tr_part[TARGET].to_numpy(), cat_features=CAT_COLS),
        eval_set=Pool(X_es, es_part[TARGET].to_numpy(), cat_features=CAT_COLS),
        use_best_model=True,
    )
    return model.predict(Pool(X_va, cat_features=CAT_COLS)).astype(float)


def generate_oof(df_train: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    log = []
    for i, fold in enumerate(cfg["oof_folds"], start=1):
        t0 = time.time()
        train_df = df_train[df_train["year_start"] <= fold["train_max_year"]].copy()
        val_df = df_train[
            (df_train["year_start"] >= fold["val_min_year"])
            & (df_train["year_start"] <= fold["val_max_year"])
        ].copy()
        if train_df.empty or val_df.empty:
            print(f"Fold {i}: skipped (empty)")
            continue
        print(
            f"Fold {i}: train_years≤{fold['train_max_year']} n={len(train_df)} | "
            f"val {fold['val_min_year']}-{fold['val_max_year']} n={len(val_df)}"
        )
        print("  training MLP...")
        p_mlp = train_mlp_fold(train_df, val_df, cfg, device)
        print("  training TabNet...")
        p_tab = train_tabnet_fold(train_df, val_df, cfg)
        print("  training CatBoost...")
        p_cat = train_catboost_fold(train_df, val_df, cfg)

        # Clip rare unstable NN OOF blow-ups to valid yield range before meta-training
        p_mlp = np.clip(p_mlp, 0.0, MAX_YIELD)
        p_tab = np.clip(p_tab, 0.0, MAX_YIELD)
        p_cat = np.clip(p_cat, 0.0, MAX_YIELD)
        for j in range(len(val_df)):
            r = val_df.iloc[j]
            rows.append(
                {
                    "fold": i,
                    "state": r["state"],
                    "district": r["district"],
                    "crop": r["crop"],
                    "season": r["season"],
                    "year_start": int(r["year_start"]),
                    "agri_year": r["agri_year"],
                    "actual_yield_t_ha": float(r[TARGET]),
                    "mlp_pred": float(p_mlp[j]),
                    "tabnet_pred": float(p_tab[j]),
                    "catboost_pred": float(p_cat[j]),
                }
            )
        elapsed = time.time() - t0
        log.append(
            {
                "fold": i,
                "train_max_year": fold["train_max_year"],
                "val_min_year": fold["val_min_year"],
                "val_max_year": fold["val_max_year"],
                "n_train": len(train_df),
                "n_val": len(val_df),
                "seconds": round(elapsed, 1),
                "val_mae_mlp": mean_absolute_error(val_df[TARGET], p_mlp),
                "val_mae_tabnet": mean_absolute_error(val_df[TARGET], p_tab),
                "val_mae_catboost": mean_absolute_error(val_df[TARGET], p_cat),
            }
        )
        print(f"  fold done in {elapsed/60:.1f} min")
    oof = pd.DataFrame(rows)
    log_df = pd.DataFrame(log)
    return oof, log_df


def select_ridge_alpha(X: np.ndarray, y: np.ndarray, years: np.ndarray, alphas: list[float], seed: int):
    """Time-aware alpha pick: train on earlier OOF years, validate on later OOF years."""
    order = np.argsort(years)
    X, y, years = X[order], y[order], years[order]
    cut = int(len(X) * 0.7)
    if cut < 100 or len(X) - cut < 50:
        return 1.0, {}
    X_tr, X_va = X[:cut], X[cut:]
    y_tr, y_va = y[:cut], y[cut:]
    scores = {}
    best_a, best_mae = 1.0, float("inf")
    for a in alphas:
        m = Ridge(alpha=a)
        m.fit(X_tr, y_tr)
        pred = m.predict(X_va)
        mae = mean_absolute_error(y_va, pred)
        scores[a] = mae
        if mae < best_mae:
            best_mae, best_a = mae, a
    return best_a, scores


def learn_weights(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-negative weights summing to 1 minimizing MAE on OOF via coarse grid."""
    best_w = np.array([1 / 3, 1 / 3, 1 / 3])
    best_mae = float("inf")
    grid = np.linspace(0, 1, 11)
    for w0 in grid:
        for w1 in grid:
            w2 = 1.0 - w0 - w1
            if w2 < -1e-9:
                continue
            w2 = max(w2, 0.0)
            w = np.array([w0, w1, w2])
            if w.sum() <= 0:
                continue
            w = w / w.sum()
            pred = X @ w
            mae = mean_absolute_error(y, pred)
            if mae < best_mae:
                best_mae, best_w = mae, w
    return best_w


def plot_actual_vs_pred(y_true, y_pred, path: Path, title: str) -> None:
    idx = np.arange(len(y_true))
    if len(idx) > 8000:
        idx = np.random.default_rng(42).choice(idx, 8000, replace=False)
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true[idx], y_pred[idx], s=6, alpha=0.25, color="#2c7fb8")
    lim = float(max(y_true.max(), y_pred.max(), 1.0))
    plt.plot([0, lim], [0, lim], "k--", lw=1)
    plt.xlabel("Actual yield (t/ha)")
    plt.ylabel("Predicted yield (t/ha)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_residuals(y_true, y_pred, path: Path) -> None:
    res = y_pred - y_true
    plt.figure(figsize=(7, 4.5))
    plt.hist(res, bins=80, color="#66c2a5", edgecolor="white")
    plt.axvline(0, color="k", ls="--")
    plt.xlabel("Residual (pred − actual) t/ha")
    plt.ylabel("Count")
    plt.title("Hybrid residual distribution")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_model_comparison(metrics_map: dict, path: Path) -> None:
    names = list(metrics_map.keys())
    mae = [metrics_map[n]["MAE"] for n in names]
    rmse = [metrics_map[n]["RMSE"] for n in names]
    r2 = [metrics_map[n]["R2"] for n in names]
    x = np.arange(len(names))
    w = 0.25
    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.bar(x - w, mae, w, label="MAE", color="#66c2a5")
    ax1.bar(x, rmse, w, label="RMSE", color="#fc8d62")
    ax1.set_ylabel("Error (t/ha)")
    ax2 = ax1.twinx()
    ax2.bar(x + w, r2, w, label="R²", color="#8da0cb")
    ax2.set_ylabel("R²")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=25, ha="right")
    ax1.set_title("Model comparison (test)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_crop_wise(crop_df: pd.DataFrame, path: Path, top_n: int = 15) -> None:
    top = crop_df.head(top_n)
    x = np.arange(len(top))
    w = 0.2
    plt.figure(figsize=(12, 5.5))
    plt.bar(x - 1.5 * w, top["mae_mlp"], w, label="MLP")
    plt.bar(x - 0.5 * w, top["mae_tabnet"], w, label="TabNet")
    plt.bar(x + 0.5 * w, top["mae_catboost"], w, label="CatBoost")
    plt.bar(x + 1.5 * w, top["mae_ridge"], w, label="Ridge")
    plt.xticks(x, top["crop"], rotation=35, ha="right")
    plt.ylabel("MAE (t/ha)")
    plt.title(f"Crop-wise MAE (top {top_n} by n)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_coefficients(coefs: pd.DataFrame, path: Path) -> None:
    plt.figure(figsize=(6, 4))
    plt.bar(coefs["base_model"], coefs["coefficient"], color="#2c7fb8")
    plt.axhline(0, color="k", lw=0.8)
    plt.ylabel("Ridge coefficient")
    plt.title("Ensemble contribution (Ridge coefficients)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def predict_hybrid(rows: list[dict] | pd.DataFrame) -> dict[str, np.ndarray]:
    """Reusable inference using production base models + saved meta-learner."""
    meta = joblib.load(MODELS_DIR / "meta_learner.pkl")
    if isinstance(rows, list):
        df = pd.DataFrame(rows)
    else:
        df = rows.copy()
    mlp = MLPAdapter(ROOT)
    tab = TabNetAdapter(ROOT)
    cat = CatBoostAdapter(ROOT)
    p_mlp = np.clip(mlp.predict(df), 0.0, MAX_YIELD)
    p_tab = np.clip(tab.predict(df), 0.0, MAX_YIELD)
    p_cat = np.clip(cat.predict(df), 0.0, MAX_YIELD)
    X = np.column_stack([p_mlp, p_tab, p_cat])
    mean = X.mean(axis=1)
    w = np.asarray(meta["weights"])
    weighted = X @ w
    ridge = meta["ridge"].predict(X)
    selected = meta["selected_method"]
    final = {"mean": mean, "weighted": weighted, "ridge": ridge}[selected]
    return {
        "mlp": p_mlp,
        "tabnet": p_tab,
        "catboost": p_cat,
        "mean": mean,
        "weighted": weighted,
        "ridge": ridge,
        "final": final,
        "selected_method": selected,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PREP_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    set_seeds(cfg["random_seed"])
    data_path = ROOT / cfg["dataset"]
    df = load_dataset(data_path)
    print(f"Loaded {len(df)} rows")

    train_df = df[df["year_start"] <= cfg["train_year_max"]].copy()
    test_df = df[df["year_start"] >= cfg["test_year_min"]].copy()
    print(f"Train period ≤{cfg['train_year_max']}: {len(train_df)} | Test ≥{cfg['test_year_min']}: {len(test_df)}")

    # --- OOF ---
    print("=== Generating chronological OOF predictions ===")
    oof, fold_log = generate_oof(train_df, cfg)
    if oof.empty:
        raise SystemExit("No OOF predictions generated.")
    oof.to_csv(RESULTS_DIR / "oof_predictions.csv", index=False)
    fold_log.to_csv(RESULTS_DIR / "training_log.csv", index=False)
    print(f"Valid OOF records: {len(oof)}")

    X_oof = oof[["mlp_pred", "tabnet_pred", "catboost_pred"]].to_numpy(dtype=np.float64)
    y_oof = oof["actual_yield_t_ha"].to_numpy(dtype=np.float64)
    years_oof = oof["year_start"].to_numpy(dtype=int)

    best_alpha, alpha_scores = select_ridge_alpha(
        X_oof, y_oof, years_oof, cfg["ridge_alphas"], cfg["random_seed"]
    )
    ridge = Ridge(alpha=best_alpha)
    ridge.fit(X_oof, y_oof)
    weights = learn_weights(X_oof, y_oof)

    # OOF validation of ensemble methods (for selection)
    oof_mean = X_oof.mean(axis=1)
    oof_w = X_oof @ weights
    oof_r = ridge.predict(X_oof)
    oof_metrics = {
        "mean": evaluate(y_oof, oof_mean),
        "weighted": evaluate(y_oof, oof_w),
        "ridge": evaluate(y_oof, oof_r),
    }
    # Select by OOF MAE (not test)
    selected = min(oof_metrics, key=lambda k: oof_metrics[k]["MAE"])
    print(f"OOF ensemble MAE: {oof_metrics}")
    print(f"Selected ensemble by OOF MAE: {selected}")

    coef_df = pd.DataFrame(
        {
            "base_model": ["mlp", "tabnet", "catboost"],
            "coefficient": ridge.coef_.tolist(),
            "intercept": [ridge.intercept_] * 3,
            "ridge_alpha": [best_alpha] * 3,
            "weighted_avg_weight": weights.tolist(),
        }
    )
    coef_df.to_csv(RESULTS_DIR / "meta_learner_coefficients.csv", index=False)

    joblib.dump(
        {
            "ridge": ridge,
            "weights": weights,
            "selected_method": selected,
            "ridge_alpha": best_alpha,
            "alpha_scores_oof": alpha_scores,
            "oof_metrics": oof_metrics,
            "base_model_paths": cfg["final_base_models"],
        },
        MODELS_DIR / "meta_learner.pkl",
    )

    # --- Final test via production base models ---
    print("=== Final test predictions (production base models) ===")
    mlp_ad = MLPAdapter(ROOT)
    tab_ad = TabNetAdapter(ROOT)
    cat_ad = CatBoostAdapter(ROOT)
    p_mlp = np.clip(mlp_ad.predict(test_df), 0.0, MAX_YIELD)
    p_tab = np.clip(tab_ad.predict(test_df), 0.0, MAX_YIELD)
    p_cat = np.clip(cat_ad.predict(test_df), 0.0, MAX_YIELD)
    y_test = test_df[TARGET].to_numpy(dtype=np.float64)
    X_test = np.column_stack([p_mlp, p_tab, p_cat])
    p_mean = X_test.mean(axis=1)
    p_w = X_test @ weights
    p_ridge = ridge.predict(X_test)
    p_final = {"mean": p_mean, "weighted": p_w, "ridge": p_ridge}[selected]

    metrics_map = {
        "MLP": evaluate(y_test, p_mlp),
        "TabNet": evaluate(y_test, p_tab),
        "CatBoost": evaluate(y_test, p_cat),
        "HybridMean": evaluate(y_test, p_mean),
        "HybridWeighted": evaluate(y_test, p_w),
        "HybridRidge": evaluate(y_test, p_ridge),
    }
    for name, m in metrics_map.items():
        print(f"{name}: MAE={m['MAE']:.4f} RMSE={m['RMSE']:.4f} R2={m['R2']:.4f}")

    prior = load_prior_metrics()
    with (RESULTS_DIR / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("model,MAE_t_per_ha,RMSE_t_per_ha,R2\n")
        seen = set()
        for name, mae, rmse, r2 in prior:
            # Prefer live test preds for the three base models
            if name in {"MLP", "TabNet", "CatBoost"}:
                continue
            f.write(f"{name},{mae:.6f},{rmse:.6f},{r2:.6f}\n")
            seen.add(name)
        for name, key in [
            ("MLP", "MLP"),
            ("TabNet", "TabNet"),
            ("CatBoost", "CatBoost"),
            ("Hybrid — Simple Mean", "HybridMean"),
            ("Hybrid — Weighted Average", "HybridWeighted"),
            ("Hybrid — Ridge Stacking", "HybridRidge"),
        ]:
            m = metrics_map[key]
            f.write(f"{name},{m['MAE']:.6f},{m['RMSE']:.6f},{m['R2']:.6f}\n")

    pred_out = test_df[ID_COLS].copy()
    pred_out["actual_yield_t_ha"] = y_test
    pred_out["mlp_pred"] = p_mlp
    pred_out["tabnet_pred"] = p_tab
    pred_out["catboost_pred"] = p_cat
    pred_out["mean_pred"] = p_mean
    pred_out["weighted_pred"] = p_w
    pred_out["ridge_pred"] = p_ridge
    pred_out["hybrid_final_pred"] = p_final
    pred_out["hybrid_residual"] = p_final - y_test
    pred_out["base_disagreement_std"] = X_test.std(axis=1)
    pred_out.to_csv(RESULTS_DIR / "predictions.csv", index=False)

    # Crop-wise
    min_n = cfg["min_crop_samples"]
    crop_rows = []
    crops = test_df["crop"].reset_index(drop=True)
    for crop, idx in crops.groupby(crops).groups.items():
        idx = list(idx)
        if len(idx) < min_n:
            continue
        crop_rows.append(
            {
                "crop": crop,
                "n_test": len(idx),
                "mae_mlp": mean_absolute_error(y_test[idx], p_mlp[idx]),
                "mae_tabnet": mean_absolute_error(y_test[idx], p_tab[idx]),
                "mae_catboost": mean_absolute_error(y_test[idx], p_cat[idx]),
                "mae_mean": mean_absolute_error(y_test[idx], p_mean[idx]),
                "mae_weighted": mean_absolute_error(y_test[idx], p_w[idx]),
                "mae_ridge": mean_absolute_error(y_test[idx], p_ridge[idx]),
                "rmse_ridge": float(np.sqrt(mean_squared_error(y_test[idx], p_ridge[idx]))),
                "r2_ridge": float(r2_score(y_test[idx], p_ridge[idx])),
            }
        )
    crop_df = pd.DataFrame(crop_rows).sort_values("n_test", ascending=False)
    crop_df.to_csv(RESULTS_DIR / "crop_wise_metrics.csv", index=False)

    plot_actual_vs_pred(
        y_test, p_final, RESULTS_DIR / "actual_vs_predicted.png", f"Hybrid ({selected}): Actual vs Predicted"
    )
    plot_residuals(y_test, p_final, RESULTS_DIR / "residual_distribution.png")
    plot_model_comparison(metrics_map, RESULTS_DIR / "model_comparison.png")
    plot_crop_wise(crop_df, RESULTS_DIR / "crop_wise_performance.png")
    plot_coefficients(coef_df, RESULTS_DIR / "ensemble_contribution.png")

    hybrid_meta = {
        "dataset_source": cfg["dataset"],
        "target": TARGET,
        "feature_cols": FEATURE_COLS,
        "categorical_features": CAT_COLS,
        "numerical_features": NUM_COLS,
        "train_year_max": cfg["train_year_max"],
        "test_year_min": cfg["test_year_min"],
        "oof_folds": cfg["oof_folds"],
        "n_oof_records": int(len(oof)),
        "oof_excluded_reason": "years before first fold validation block have no OOF preds",
        "ridge_alpha": best_alpha,
        "ridge_alpha_scores_oof": {str(k): v for k, v in alpha_scores.items()},
        "weights": weights.tolist(),
        "selected_method": selected,
        "oof_ensemble_metrics": oof_metrics,
        "test_metrics": metrics_map,
        "base_model_paths": cfg["final_base_models"],
        "oof_compute_note": cfg.get("oof_note"),
        "random_seed": cfg["random_seed"],
    }
    with (MODELS_DIR / "hybrid_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(hybrid_meta, f, indent=2)
    with (PREP_DIR / "hybrid_preprocessing_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                **hybrid_meta,
                "base_preprocessing": {
                    "mlp": "one-hot state/crop/season + district frequency + z-score nums (mlp/preprocessing)",
                    "tabnet": "label-encode cats + median impute nums (tabnet/preprocessing)",
                    "catboost": "native categorical columns; numeric NaNs allowed (catboost/preprocessing)",
                },
            },
            f,
            indent=2,
        )

    # Smoke inference
    sample = predict_hybrid(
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
    print(f"Inference OK; final={float(sample['final'][0]):.4f} via {sample['selected_method']}")
    print("Hybrid artifacts written under hybrid/")


if __name__ == "__main__":
    main()
