"""Inference adapters for existing MLP / TabNet / CatBoost artifacts (read-only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Prefer installed CatBoost over local experiment package directory.
_ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if Path(p).resolve() != _ROOT.resolve()] + [str(_ROOT)]

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from pytorch_tabnet.tab_model import TabNetRegressor

ROOT = _ROOT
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


def clean_cat(series: pd.Series) -> pd.Series:
    return (
        series.fillna(UNK)
        .astype(str)
        .str.strip()
        .replace({"": UNK, "nan": UNK, "NaN": UNK, "None": UNK, "<NA>": UNK})
    )


def _ensure_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in CAT_COLS:
        if c not in out.columns:
            raise ValueError(f"Missing categorical column: {c}")
        out[c] = clean_cat(out[c])
    for c in NUM_COLS:
        if c not in out.columns:
            out[c] = np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


# ----- MLP -----
class MLPPreprocessor:
    def __init__(self, meta: dict):
        p = meta["preprocessor"]
        self.onehot_cats = p["onehot_cats"]
        self.district_freq = {k: float(v) for k, v in p["district_freq"].items()}
        self.district_default_freq = float(p["district_default_freq"])
        self.num_medians = {k: float(v) for k, v in p["num_medians"].items()}
        self.num_means = {k: float(v) for k, v in p["num_means"].items()}
        self.num_stds = {k: float(v) for k, v in p["num_stds"].items()}
        self.feature_names = list(p["feature_names"])
        self.cat_onehot = list(p.get("cat_onehot", ["state", "crop", "season"]))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        df = _ensure_frame(df)
        parts = []
        n = len(df)
        for col in self.cat_onehot:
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
            [self.district_freq.get(v, self.district_default_freq) for v in dist.tolist()],
            dtype=np.float64,
        ).reshape(-1, 1)
        parts.append(freq)
        for col in NUM_COLS:
            s = df[col].astype(float).fillna(self.num_medians[col]).to_numpy(dtype=np.float64)
            s = (s - self.num_means[col]) / self.num_stds[col]
            parts.append(s.reshape(-1, 1))
        return np.hstack(parts)


class YieldMLP(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_layers: list[int], dropout_rates: list[float]):
        super().__init__()
        layers: list[torch.nn.Module] = []
        prev = input_dim
        for i, width in enumerate(hidden_layers):
            layers.append(torch.nn.Linear(prev, width))
            if i < 2:
                layers.append(torch.nn.BatchNorm1d(width))
            layers.append(torch.nn.ReLU())
            if i < len(dropout_rates):
                layers.append(torch.nn.Dropout(dropout_rates[i]))
            prev = width
        layers.append(torch.nn.Linear(prev, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPAdapter:
    def __init__(self, root: Path = ROOT):
        meta = json.loads((root / "mlp" / "preprocessing" / "preprocessing_metadata.json").read_text(encoding="utf-8"))
        self.prep = MLPPreprocessor(meta)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(root / "mlp" / "models" / "crop_yield_mlp.pt", map_location=device, weights_only=False)
        self.model = YieldMLP(int(ckpt["input_dim"]), list(ckpt["hidden_layers"]), list(ckpt["dropout_rates"]))
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = np.ascontiguousarray(self.prep.transform(df), dtype=np.float64)
        outs = []
        for start in range(0, len(X), 4096):
            xb = torch.from_numpy(X[start : start + 4096]).float().to(self.device)
            outs.append(self.model(xb).cpu().numpy())
        return np.vstack(outs).ravel()


# ----- TabNet -----
class TabNetPreprocessor:
    def __init__(self, meta: dict):
        self.cat_cols = list(meta["categorical_features"])
        self.num_cols = list(meta["numerical_features"])
        self.feature_cols = list(meta["feature_cols"])
        self.cat_maps = meta["cat_maps"]
        self.num_medians = {k: float(v) for k, v in meta["num_medians"].items()}
        self.unk = meta.get("unknown_token", UNK)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        df = _ensure_frame(df)
        parts = []
        for col in self.cat_cols:
            mapping = self.cat_maps[col]
            unk_id = mapping[self.unk]
            cleaned = clean_cat(df[col])
            encoded = cleaned.map(lambda v, m=mapping, u=unk_id: m.get(v, u))
            parts.append(encoded.to_numpy(dtype=np.float64).reshape(-1, 1))
        for col in self.num_cols:
            series = df[col].astype(float).fillna(self.num_medians[col])
            parts.append(series.to_numpy(dtype=np.float64).reshape(-1, 1))
        return np.hstack(parts)


class TabNetAdapter:
    def __init__(self, root: Path = ROOT):
        meta = json.loads(
            (root / "tabnet" / "preprocessing" / "preprocessing_metadata.json").read_text(encoding="utf-8")
        )
        self.prep = TabNetPreprocessor(meta)
        self.model = TabNetRegressor()
        self.model.load_model(str(root / "tabnet" / "models" / "crop_yield_tabnet.zip"))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = np.ascontiguousarray(self.prep.transform(df), dtype=np.float64)
        return self.model.predict(X).ravel()


# ----- CatBoost -----
class CatBoostAdapter:
    def __init__(self, root: Path = ROOT):
        meta = json.loads(
            (root / "catboost" / "preprocessing" / "preprocessing_metadata.json").read_text(encoding="utf-8")
        )
        self.feature_cols = list(meta["feature_cols"])
        self.cat_cols = list(meta["categorical_features"])
        self.num_cols = list(meta["numerical_features"])
        self.model = CatBoostRegressor()
        self.model.load_model(str(root / "catboost" / "models" / "crop_yield_catboost.cbm"))

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        df = _ensure_frame(df)
        X = df[self.feature_cols].copy()
        for c in self.cat_cols:
            X[c] = clean_cat(X[c])
        for c in self.num_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        return self.model.predict(X).astype(float)
