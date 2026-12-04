"""Independent MLP crop-yield experiment (does not modify ml/ or tabnet/).

Reads data/processed/crop_yield_modeling_table.csv, trains a PyTorch MLP
regressor, and writes artifacts only under mlp/.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "crop_yield_modeling_table.csv"
TABNET_METRICS = ROOT / "tabnet" / "results" / "metrics.csv"
MLP_DIR = Path(__file__).resolve().parent
MODELS_DIR = MLP_DIR / "models"
RESULTS_DIR = MLP_DIR / "results"
PREP_DIR = MLP_DIR / "preprocessing"

TARGET = "yield_tonnes_ha"
MAX_YIELD_T_HA = 100.0
TRAIN_YEAR_MAX = 2015
TEST_YEAR_MIN = 2016
RANDOM_SEED = 42
VAL_FRACTION = 0.15

CAT_ONEHOT = ["state", "crop", "season"]  # moderate cardinality
CAT_FREQ = ["district"]  # high cardinality → frequency encoding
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
ID_COLS = ["state", "district", "crop", "season", "year_start", "agri_year"]
UNK = "__UNK__"

# Baseline + TabNet reference (same dataset/split); TabNet overwritten from file if present
BASELINE_METRICS = [
    ("LinearRegression", 2.719056, 5.829915, 0.760574),
    ("DecisionTree", 1.650138, 3.887062, 0.893564),
    ("RandomForest", 1.416561, 3.588844, 0.909269),
]

DEFAULT_HIDDEN = [512, 256, 128, 64]
DEFAULT_DROPOUT = [0.30, 0.25, 0.15]


def set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_comparison_rows() -> list[tuple[str, float, float, float]]:
    rows = list(BASELINE_METRICS)
    if TABNET_METRICS.exists():
        df = pd.read_csv(TABNET_METRICS)
        hit = df[df["model"] == "TabNet"]
        if not hit.empty:
            r = hit.iloc[0]
            rows.append(
                (
                    "TabNet",
                    float(r["MAE_t_per_ha"]),
                    float(r["RMSE_t_per_ha"]),
                    float(r["R2"]),
                )
            )
    return rows


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Modeling table not found: {path}")
    df = pd.read_csv(path)
    required = CAT_ONEHOT + CAT_FREQ + NUM_COLS + [TARGET, "agri_year"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CAT_ONEHOT + CAT_FREQ:
        df[c] = (
            df[c]
            .fillna(UNK)
            .astype(str)
            .str.strip()
            .replace({"": UNK, "nan": UNK, "NaN": UNK, "None": UNK, "<NA>": UNK})
        )
    before = len(df)
    df = df[df[TARGET].notna() & (df[TARGET] > 0) & (df[TARGET] <= MAX_YIELD_T_HA)]
    print(f"Loaded {before} rows; after yield filter: {len(df)}")
    return df.reset_index(drop=True)


class Preprocessor:
    """Fit on train-fit only. One-hot (state/crop/season) + district frequency + scaled nums."""

    def __init__(self):
        self.onehot_cats: dict[str, list[str]] = {}
        self.district_freq: dict[str, float] = {}
        self.district_default_freq = 0.0
        self.num_medians: dict[str, float] = {}
        self.num_means: dict[str, float] = {}
        self.num_stds: dict[str, float] = {}
        self.feature_names: list[str] = []

    def _clean_cat(self, series: pd.Series) -> pd.Series:
        return (
            series.fillna(UNK)
            .astype(str)
            .str.strip()
            .replace({"": UNK, "nan": UNK, "NaN": UNK, "None": UNK, "<NA>": UNK})
        )

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        self.onehot_cats = {}
        for col in CAT_ONEHOT:
            vals = sorted(set(self._clean_cat(df[col]).tolist()) | {UNK})
            self.onehot_cats[col] = vals

        dist = self._clean_cat(df["district"])
        counts = dist.value_counts(normalize=True)
        self.district_freq = {k: float(v) for k, v in counts.items()}
        self.district_default_freq = float(1.0 / max(len(dist), 1))

        self.num_medians = {}
        self.num_means = {}
        self.num_stds = {}
        for col in NUM_COLS:
            s = df[col].astype(float)
            med = float(s.median(skipna=True)) if s.notna().any() else 0.0
            self.num_medians[col] = med
            filled = s.fillna(med)
            mean = float(filled.mean())
            std = float(filled.std(ddof=0))
            if std < 1e-12:
                std = 1.0
            self.num_means[col] = mean
            self.num_stds[col] = std

        # Build feature name list (stable order)
        names: list[str] = []
        for col in CAT_ONEHOT:
            for v in self.onehot_cats[col]:
                names.append(f"{col}={v}")
        names.append("district_freq")
        names.extend(NUM_COLS)
        self.feature_names = names
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts: list[np.ndarray] = []
        n = len(df)
        for col in CAT_ONEHOT:
            cats = self.onehot_cats[col]
            cleaned = self._clean_cat(df[col])
            mat = np.zeros((n, len(cats)), dtype=np.float64)
            index = {c: i for i, c in enumerate(cats)}
            unk_i = index[UNK]
            for i, val in enumerate(cleaned.tolist()):
                mat[i, index.get(val, unk_i)] = 1.0
            parts.append(mat)

        dist = self._clean_cat(df["district"])
        freq = np.array(
            [self.district_freq.get(v, self.district_default_freq) for v in dist.tolist()],
            dtype=np.float64,
        ).reshape(-1, 1)
        parts.append(freq)

        for col in NUM_COLS:
            s = df[col].astype(float).fillna(self.num_medians[col]).to_numpy(dtype=np.float64)
            s = (s - self.num_means[col]) / self.num_stds[col]
            parts.append(s.reshape(-1, 1))

        return np.hstack(parts)

    def to_metadata(self) -> dict:
        return {
            "encoding": {
                "state_crop_season": "one-hot",
                "district": "frequency (train-fit proportions)",
                "numeric": "median impute + z-score (train-fit)",
            },
            "onehot_cats": self.onehot_cats,
            "district_freq": self.district_freq,
            "district_default_freq": self.district_default_freq,
            "num_medians": self.num_medians,
            "num_means": self.num_means,
            "num_stds": self.num_stds,
            "feature_names": self.feature_names,
            "cat_onehot": CAT_ONEHOT,
            "cat_freq": CAT_FREQ,
            "num_cols": NUM_COLS,
            "unknown_token": UNK,
            "n_features": len(self.feature_names),
        }

    @classmethod
    def from_metadata(cls, meta: dict) -> "Preprocessor":
        prep = cls()
        prep.onehot_cats = meta["onehot_cats"]
        prep.district_freq = {k: float(v) for k, v in meta["district_freq"].items()}
        prep.district_default_freq = float(meta["district_default_freq"])
        prep.num_medians = {k: float(v) for k, v in meta["num_medians"].items()}
        prep.num_means = {k: float(v) for k, v in meta["num_means"].items()}
        prep.num_stds = {k: float(v) for k, v in meta["num_stds"].items()}
        prep.feature_names = list(meta["feature_names"])
        return prep


class YieldMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_layers: list[int] | None = None,
        dropout_rates: list[float] | None = None,
    ):
        super().__init__()
        hidden_layers = list(hidden_layers or DEFAULT_HIDDEN)
        dropout_rates = list(dropout_rates or DEFAULT_DROPOUT)
        if len(dropout_rates) < len(hidden_layers) - 1:
            raise ValueError("Need dropout after each of the first N-1 hidden layers")

        layers: list[nn.Module] = []
        prev = input_dim
        for i, width in enumerate(hidden_layers):
            layers.append(nn.Linear(prev, width))
            if i < 2:  # BN on first two dense blocks as specified
                layers.append(nn.BatchNorm1d(width))
            layers.append(nn.ReLU())
            if i < len(dropout_rates):
                layers.append(nn.Dropout(dropout_rates[i]))
            prev = width
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers
        self.dropout_rates = dropout_rates

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate_numpy(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


@torch.no_grad()
def predict_array(model: YieldMLP, X: np.ndarray, device: torch.device, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    outs = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start : start + batch_size]).float().to(device)
        outs.append(model(xb).cpu().numpy())
    return np.vstack(outs).ravel()


def permutation_importance(
    model: YieldMLP,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    device: torch.device,
    n_repeats: int = 3,
    max_rows: int = 8000,
) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    if len(X) > max_rows:
        idx = rng.choice(len(X), size=max_rows, replace=False)
        X = X[idx]
        y = y[idx]

    base_pred = predict_array(model, X, device)
    base_mae = mean_absolute_error(y, base_pred)
    rows = []
    # Group one-hot features by original column for readable importance
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(feature_names):
        if "=" in name:
            key = name.split("=", 1)[0] + "_*"
        else:
            key = name
        groups.setdefault(key, []).append(i)

    for gname, cols in groups.items():
        deltas = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            perm_idx = rng.permutation(len(X_perm))
            for c in cols:
                X_perm[:, c] = X[perm_idx, c]
            mae = mean_absolute_error(y, predict_array(model, X_perm, device))
            deltas.append(mae - base_mae)
        rows.append(
            {
                "feature": gname,
                "importance_mae_increase": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas)),
                "baseline_mae": float(base_mae),
            }
        )
    out = pd.DataFrame(rows).sort_values("importance_mae_increase", ascending=False)
    return out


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
    plt.title("MLP: Actual vs Predicted Yield")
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
    plt.title("MLP residual distribution")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_feature_importance(fi: pd.DataFrame, path: Path, top_n: int = 20) -> None:
    top = fi.head(top_n).iloc[::-1]
    plt.figure(figsize=(8, 5.5))
    plt.barh(top["feature"], top["importance_mae_increase"], color="#2c7fb8")
    plt.xlabel("MAE increase when permuted (t/ha)")
    plt.title("MLP permutation feature importance")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_training_curves(log_df: pd.DataFrame, path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(log_df["epoch"], log_df["train_loss"], label="Train MSE", color="#2c7fb8")
    ax1.plot(log_df["epoch"], log_df["val_loss"], label="Val MSE", color="#fc8d62")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE loss")
    ax1.set_title("MLP training curves")
    ax2 = ax1.twinx()
    ax2.plot(log_df["epoch"], log_df["lr"], label="LR", color="#8da0cb", linestyle="--", alpha=0.8)
    ax2.set_ylabel("Learning rate")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_checkpoint(
    path: Path,
    model: YieldMLP,
    hyperparams: dict,
    best_val_mae: float,
    best_epoch: int,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": model.input_dim,
            "hidden_layers": model.hidden_layers,
            "dropout_rates": model.dropout_rates,
            "hyperparams": hyperparams,
            "best_val_mae": best_val_mae,
            "best_epoch": best_epoch,
            "target": TARGET,
            "target_unit": "tonnes/hectare",
        },
        path,
    )


def load_model(path: Path, device: torch.device) -> YieldMLP:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = YieldMLP(
        input_dim=int(ckpt["input_dim"]),
        hidden_layers=list(ckpt["hidden_layers"]),
        dropout_rates=list(ckpt["dropout_rates"]),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def predict_yield(rows: list[dict] | pd.DataFrame) -> np.ndarray:
    """Load saved MLP + preprocessing and predict yield (t/ha)."""
    meta_path = PREP_DIR / "preprocessing_metadata.json"
    with meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)
    prep = Preprocessor.from_metadata(meta["preprocessor"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(MODELS_DIR / "crop_yield_mlp.pt", device)

    if isinstance(rows, list):
        df = pd.DataFrame(rows)
    else:
        df = rows.copy()
    for c in CAT_ONEHOT + CAT_FREQ:
        if c not in df.columns:
            raise ValueError(f"Missing categorical feature: {c}")
    for c in NUM_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    X = np.ascontiguousarray(prep.transform(df), dtype=np.float64)
    return predict_array(model, X, device)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    set_seeds(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    df = load_dataset(DATA_PATH)
    train_period = df[df["year_start"] <= TRAIN_YEAR_MAX].copy()
    test_df = df[df["year_start"] >= TEST_YEAR_MIN].copy()
    if train_period.empty or test_df.empty:
        raise SystemExit("Chronological split produced empty train or test set.")

    fit_df, val_df = train_test_split(
        train_period, test_size=VAL_FRACTION, random_state=RANDOM_SEED, shuffle=True
    )
    print(f"Split — fit: {len(fit_df)}, val: {len(val_df)}, test: {len(test_df)}")

    prep = Preprocessor().fit(fit_df)
    X_fit = np.ascontiguousarray(prep.transform(fit_df), dtype=np.float64)
    X_val = np.ascontiguousarray(prep.transform(val_df), dtype=np.float64)
    X_test = np.ascontiguousarray(prep.transform(test_df), dtype=np.float64)
    y_fit = fit_df[TARGET].to_numpy(dtype=np.float64)
    y_val = val_df[TARGET].to_numpy(dtype=np.float64)
    y_test = test_df[TARGET].to_numpy(dtype=np.float64)
    print(f"Feature dim: {X_fit.shape[1]}")

    hyperparams = {
        "hidden_layers": DEFAULT_HIDDEN,
        "dropout_rates": DEFAULT_DROPOUT,
        "activation": "ReLU",
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "weight_decay": 1e-5,
        "batch_size": 512,
        "max_epochs": 200,
        "early_stopping_patience": 20,
        "loss_function": "MSELoss",
        "scheduler": "ReduceLROnPlateau(factor=0.5, patience=5)",
    }

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_fit).float(),
            torch.from_numpy(y_fit).float().unsqueeze(1),
        ),
        batch_size=hyperparams["batch_size"],
        shuffle=True,
        drop_last=False,
    )
    val_x = torch.from_numpy(X_val).float().to(device)
    val_y = torch.from_numpy(y_val).float().unsqueeze(1).to(device)

    model = YieldMLP(X_fit.shape[1], DEFAULT_HIDDEN, DEFAULT_DROPOUT).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=hyperparams["learning_rate"],
        weight_decay=hyperparams["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_mae = float("inf")
    best_epoch = -1
    patience_left = hyperparams["early_stopping_patience"]
    model_path = MODELS_DIR / "crop_yield_mlp.pt"
    log_rows = []

    print("Training MLP...")
    for epoch in range(1, hyperparams["max_epochs"] + 1):
        model.train()
        running = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(xb)
            n_seen += len(xb)
        train_loss = running / max(n_seen, 1)

        model.eval()
        with torch.no_grad():
            val_pred = model(val_x)
            val_loss = float(criterion(val_pred, val_y).item())
            val_mae = float(torch.mean(torch.abs(val_pred - val_y)).item())
        lr_now = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_mae)

        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_mae": val_mae,
                "lr": lr_now,
            }
        )
        print(
            f"epoch {epoch:3d} | train_mse={train_loss:.4f} "
            f"val_mse={val_loss:.4f} val_mae={val_mae:.4f} lr={lr_now:.6g}"
        )

        if val_mae < best_val_mae - 1e-6:
            best_val_mae = val_mae
            best_epoch = epoch
            patience_left = hyperparams["early_stopping_patience"]
            save_checkpoint(model_path, model, hyperparams, best_val_mae, best_epoch)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Early stopping at epoch {epoch}; best_epoch={best_epoch}")
                break

    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(RESULTS_DIR / "training_log.csv", index=False)

    # Reload best weights
    model = load_model(model_path, device)
    y_pred = predict_array(model, X_test, device)
    metrics = evaluate_numpy(y_test, y_pred)
    print(
        f"MLP test — MAE={metrics['MAE']:.4f} "
        f"RMSE={metrics['RMSE']:.4f} R2={metrics['R2']:.4f}"
    )

    # Metrics comparison
    cmp_rows = load_comparison_rows()
    with (RESULTS_DIR / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("model,MAE_t_per_ha,RMSE_t_per_ha,R2\n")
        for name, mae, rmse, r2 in cmp_rows:
            f.write(f"{name},{mae:.6f},{rmse:.6f},{r2:.6f}\n")
        f.write(f"MLP,{metrics['MAE']:.6f},{metrics['RMSE']:.6f},{metrics['R2']:.6f}\n")

    pred_df = test_df[ID_COLS].copy()
    pred_df["actual_yield_t_ha"] = y_test
    pred_df["predicted_yield_t_ha"] = y_pred
    pred_df.to_csv(RESULTS_DIR / "predictions.csv", index=False)

    print("Computing permutation importance...")
    fi = permutation_importance(model, X_test, y_test, prep.feature_names, device)
    fi.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    plot_actual_vs_predicted(y_test, y_pred, RESULTS_DIR / "actual_vs_predicted.png")
    plot_residuals(y_test, y_pred, RESULTS_DIR / "residual_distribution.png")
    plot_feature_importance(fi, RESULTS_DIR / "feature_importance.png")
    plot_training_curves(log_df, RESULTS_DIR / "training_curves.png")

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
        "best_epoch": best_epoch,
        "best_val_mae": best_val_mae,
        "random_seed": RANDOM_SEED,
        "device": str(device),
        "model_version": "PyTorch YieldMLP",
        "metrics_test": metrics,
        "preprocessor": prep.to_metadata(),
    }
    with (PREP_DIR / "preprocessing_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Smoke-test reload + inference
    sample = predict_yield(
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
    assert np.isfinite(sample).all(), "Non-finite prediction from reloaded model"
    print(f"Reload OK; sample pred={float(sample[0]):.4f} t/ha")
    print("MLP artifacts written under mlp/models, mlp/results, mlp/preprocessing")


if __name__ == "__main__":
    main()
