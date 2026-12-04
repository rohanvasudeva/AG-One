"""Baseline crop-yield prediction for India (MoA APY + compatible joins).

Target: yield_tonnes_ha (tonnes per hectare) from MoA district APY.
Does NOT use area_ha or production_tonnes as features (target leakage).

Compatible joins (state + year where applicable):
- NASA POWER capital weather aggregated to agricultural year start
- RBI state fertiliser NPK (2013-14 onward)
- SHC state-level soil medians (static; not year-specific)

Chronological split: train on earlier agri-years, test on later years.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = Path(__file__).resolve().parent / "models"
RESULTS = Path(__file__).resolve().parent / "results"

MOA_PATH = PROCESSED / "moa_district_apy_1997_2020_cleaned.csv"
if not MOA_PATH.exists():
    MOA_PATH = RAW / "crop_production" / "moa_district_apy_1997_2020.csv"

WEATHER_PATH = RAW / "weather" / "nasa_power_state_capitals_daily_1997_2024.csv"
FERT_PATH = RAW / "fertilizers" / "rbi_table89_statewise_fertiliser_consumption_npk.csv"
SOIL_PATH = RAW / "soil" / "shc_state_npk_ph_oc_summary.csv"

# MoA abbreviated state codes -> English names used in weather/fertilizer/soil
STATE_CODE_MAP = {
    "AN": "Andaman and Nicobar Islands",
    "AP": "Andhra Pradesh",
    "AR": "Arunachal Pradesh",
    "AS": "Assam",
    "BR": "Bihar",
    "CG": "Chhattisgarh",
    "CH": "Chandigarh",
    "DD": "Daman and Diu",
    "DL": "Delhi",
    "DN": "Dadra and Nagar Haveli",
    "GA": "Goa",
    "GJ": "Gujarat",
    "HP": "Himachal Pradesh",
    "HR": "Haryana",
    "JH": "Jharkhand",
    "JK": "Jammu and Kashmir",
    "KA": "Karnataka",
    "KL": "Kerala",
    "LA": "Ladakh",
    "ME": "Meghalaya",
    "MH": "Maharashtra",
    "MI": "Mizoram",
    "MN": "Manipur",
    "MP": "Madhya Pradesh",
    "NG": "Nagaland",
    "OD": "Odisha",
    "PB": "Punjab",
    "PU": "Puducherry",
    "RJ": "Rajasthan",
    "SK": "Sikkim",
    "TG": "Telangana",
    "TN": "Tamil Nadu",
    "TR": "Tripura",
    "UP": "Uttar Pradesh",
    "UT": "Uttarakhand",
    "WB": "West Bengal",
}

SOIL_STATE_ALIASES = {
    "ANDAMAN & NICOBAR": "Andaman and Nicobar Islands",
    "ANDHRA PRADESH": "Andhra Pradesh",
    "ARUNACHAL PRADESH": "Arunachal Pradesh",
    "ASSAM": "Assam",
    "BIHAR": "Bihar",
    "CHHATTISGARH": "Chhattisgarh",
    "DADRA AND NAGAR HAVELI AND DAMAN AND DIU": "Dadra and Nagar Haveli",
    "GOA": "Goa",
    "GUJARAT": "Gujarat",
    "HARYANA": "Haryana",
    "HIMACHAL PRADESH": "Himachal Pradesh",
    "JAMMU & KASHMIR": "Jammu and Kashmir",
    "JHARKHAND": "Jharkhand",
    "KARNATAKA": "Karnataka",
    "KERALA": "Kerala",
    "LADAKH": "Ladakh",
    "MADHYA PRADESH": "Madhya Pradesh",
    "MAHARASHTRA": "Maharashtra",
    "MEGHALAYA": "Meghalaya",
    "MIZORAM": "Mizoram",
    "NAGALAND": "Nagaland",
    "ODISHA": "Odisha",
    "PUDUCHERRY": "Puducherry",
    "PUNJAB": "Punjab",
    "RAJASTHAN": "Rajasthan",
    "SIKKIM": "Sikkim",
    "TAMIL NADU": "Tamil Nadu",
    "TELANGANA": "Telangana",
    "TRIPURA": "Tripura",
    "UTTAR PRADESH": "Uttar Pradesh",
    "UTTARAKHAND": "Uttarakhand",
    "WEST BENGAL": "West Bengal",
}

FERT_STATE_ALIASES = {
    "Jammu & Kashmir": "Jammu and Kashmir",
    "Daman & Diu": "Daman and Diu",
    "Dadra & Nagar Haveli": "Dadra and Nagar Haveli",
    "Andaman and Nicobar Islands": "Andaman and Nicobar Islands",
}

# Drop extreme unit outliers (mostly coconut / mixed units); keep typical field crops + sugarcane
MAX_YIELD_T_HA = 100.0
TRAIN_YEAR_MAX = 2015  # agri-year start <= 2015 -> train
TEST_YEAR_MIN = 2016


def agri_year_start(year_str: str) -> int | None:
    m = re.match(r"^\s*(\d{4})", year_str or "")
    return int(m.group(1)) if m else None


def to_float(value):
    if value is None:
        return None
    s = str(value).strip().replace(",", "")
    if s == "" or s.lower() in {"na", "nan", "-", "."}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def load_moa() -> list[dict]:
    rows = []
    with MOA_PATH.open(encoding="utf-8", newline="", errors="replace") as f:
        for r in csv.DictReader(f):
            state_code = (r.get("state") or "").strip()
            if state_code not in STATE_CODE_MAP:
                continue
            year_start = agri_year_start(r.get("year") or "")
            if year_start is None:
                continue
            yield_v = to_float(r.get("yield_tonnes_ha"))
            area_v = to_float(r.get("area_ha"))
            if yield_v is None or yield_v <= 0 or yield_v > MAX_YIELD_T_HA:
                continue
            if area_v is None or area_v <= 0:
                continue
            rows.append(
                {
                    "state": STATE_CODE_MAP[state_code],
                    "state_code": state_code,
                    "district": (r.get("district") or "").strip().upper(),
                    "crop": (r.get("crop") or "").strip(),
                    "season": (r.get("season") or "").strip(),
                    "year_start": year_start,
                    "agri_year": (r.get("year") or "").strip(),
                    "yield_tonnes_ha": yield_v,
                }
            )
    return rows


def load_weather_by_state_year() -> dict[tuple[str, int], dict]:
    """Aggregate NASA POWER daily weather to calendar year of agri-year start."""
    buckets: dict[tuple[str, int], dict] = defaultdict(
        lambda: {
            "t_max": [],
            "t_min": [],
            "t_mean": [],
            "rh": [],
            "precip": [],
            "wind": [],
            "monsoon_precip": [],
        }
    )
    with WEATHER_PATH.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            state = (r.get("state") or "").strip()
            date = (r.get("date") or "").strip()
            if len(date) < 7:
                continue
            year = int(date[0:4])
            month = int(date[5:7])
            key = (state, year)
            for src, dst in (
                ("t2m_max_c", "t_max"),
                ("t2m_min_c", "t_min"),
                ("t2m_c", "t_mean"),
                ("rh2m_pct", "rh"),
                ("ws2m_m_s", "wind"),
            ):
                v = to_float(r.get(src))
                if v is not None and v > -900:  # NASA POWER missing often -999
                    buckets[key][dst].append(v)
            precip = to_float(r.get("precipitation_mm"))
            if precip is not None and precip > -900:
                buckets[key]["precip"].append(max(precip, 0.0))
                if 6 <= month <= 9:
                    buckets[key]["monsoon_precip"].append(max(precip, 0.0))

    out = {}
    for key, vals in buckets.items():
        if not vals["t_mean"]:
            continue
        out[key] = {
            "weather_t_mean_c": float(np.mean(vals["t_mean"])),
            "weather_t_max_c": float(np.mean(vals["t_max"])) if vals["t_max"] else None,
            "weather_t_min_c": float(np.mean(vals["t_min"])) if vals["t_min"] else None,
            "weather_rh_pct": float(np.mean(vals["rh"])) if vals["rh"] else None,
            "weather_precip_mm": float(np.sum(vals["precip"])) if vals["precip"] else None,
            "weather_monsoon_precip_mm": (
                float(np.sum(vals["monsoon_precip"])) if vals["monsoon_precip"] else None
            ),
            "weather_wind_m_s": float(np.mean(vals["wind"])) if vals["wind"] else None,
        }
    return out


def load_fertilizer() -> dict[tuple[str, int], float]:
    out = {}
    with FERT_PATH.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        year_cols = [c for c in (reader.fieldnames or []) if re.match(r"^\d{4}-\d{2}$", c)]
        for r in reader:
            raw_state = (r.get("State/Union Territory/Zone") or "").strip()
            if not raw_state or "ZONE" in raw_state.upper() or raw_state.upper().startswith("ALL"):
                continue
            if "Sub Total" in raw_state or "Total" in raw_state:
                continue
            state = FERT_STATE_ALIASES.get(raw_state, raw_state)
            for yc in year_cols:
                year_start = int(yc.split("-")[0])
                val = to_float(r.get(yc))
                if val is not None:
                    out[(state, year_start)] = val
    return out


def load_soil_state() -> dict[str, dict]:
    out = {}
    with SOIL_PATH.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            raw = (r.get("state_name") or "").strip().upper()
            state = SOIL_STATE_ALIASES.get(raw)
            if not state:
                continue
            out[state] = {
                "soil_ph_median": to_float(r.get("pH_median")),
                "soil_oc_pct_median": to_float(r.get("OC_pct_median")),
                "soil_n_kg_ha_median": to_float(r.get("N_kg_ha_median")),
                "soil_p_kg_ha_median": to_float(r.get("P_kg_ha_median")),
                "soil_k_kg_ha_median": to_float(r.get("K_kg_ha_median")),
            }
    return out


def build_modeling_table() -> tuple[list[dict], dict]:
    print("Loading MoA APY...")
    moa = load_moa()
    print(f"  MoA usable rows: {len(moa)}")
    print("Aggregating NASA POWER weather by state-year...")
    weather = load_weather_by_state_year()
    print(f"  weather keys: {len(weather)}")
    print("Loading RBI fertiliser...")
    fert = load_fertilizer()
    print(f"  fertilizer keys: {len(fert)}")
    print("Loading SHC state soil medians...")
    soil = load_soil_state()
    print(f"  soil states: {len(soil)}")

    joined = []
    weather_hits = fert_hits = soil_hits = 0
    for r in moa:
        key = (r["state"], r["year_start"])
        w = weather.get(key)
        if w:
            weather_hits += 1
            r.update(w)
        else:
            r.update(
                {
                    "weather_t_mean_c": None,
                    "weather_t_max_c": None,
                    "weather_t_min_c": None,
                    "weather_rh_pct": None,
                    "weather_precip_mm": None,
                    "weather_monsoon_precip_mm": None,
                    "weather_wind_m_s": None,
                }
            )
        fval = fert.get(key)
        if fval is not None:
            fert_hits += 1
        r["fertilizer_npk_thousand_tonnes"] = fval
        s = soil.get(r["state"])
        if s:
            soil_hits += 1
            r.update(s)
        else:
            r.update(
                {
                    "soil_ph_median": None,
                    "soil_oc_pct_median": None,
                    "soil_n_kg_ha_median": None,
                    "soil_p_kg_ha_median": None,
                    "soil_k_kg_ha_median": None,
                }
            )
        joined.append(r)

    meta = {
        "moa_rows": len(moa),
        "joined_rows": len(joined),
        "weather_match_rate": weather_hits / len(joined) if joined else 0,
        "fertilizer_match_rate": fert_hits / len(joined) if joined else 0,
        "soil_match_rate": soil_hits / len(joined) if joined else 0,
        "max_yield_filter_t_ha": MAX_YIELD_T_HA,
        "moa_path": str(MOA_PATH.relative_to(ROOT)).replace("\\", "/"),
    }
    return joined, meta


def rows_to_xy(rows: list[dict]):
    cat_cols = ["state", "district", "crop", "season"]
    num_cols = [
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
    # Require weather match for modeling set (core climate features)
    usable = [r for r in rows if r.get("weather_t_mean_c") is not None]
    X = {c: [] for c in cat_cols + num_cols}
    y = []
    years = []
    meta_rows = []
    for r in usable:
        for c in cat_cols:
            X[c].append(r[c])
        for c in num_cols:
            X[c].append(r.get(c))
        y.append(r["yield_tonnes_ha"])
        years.append(r["year_start"])
        meta_rows.append(
            {
                "state": r["state"],
                "district": r["district"],
                "crop": r["crop"],
                "season": r["season"],
                "year_start": r["year_start"],
                "agri_year": r["agri_year"],
                "yield_tonnes_ha": r["yield_tonnes_ha"],
            }
        )
    return X, np.array(y, dtype=float), np.array(years, dtype=int), cat_cols, num_cols, meta_rows, usable


def dict_cols_to_matrix(Xdict, cols):
    # Keep as list-of-dicts for ColumnTransformer via numpy object array builder
    n = len(Xdict[cols[0]])
    records = []
    for i in range(n):
        records.append({c: Xdict[c][i] for c in cols})
    return records


def make_xy_arrays(records, cat_cols, num_cols):
    X_cat = np.array([[r[c] for c in cat_cols] for r in records], dtype=object)
    X_num = np.array(
        [[np.nan if r[c] is None else r[c] for c in num_cols] for r in records],
        dtype=float,
    )
    return X_cat, X_num


def build_pipeline(model):
    cat_cols_idx = list(range(4))  # state, district, crop, season
    num_cols_idx = list(range(4, 4 + 14))
    # Use OneHot for state/season/crop (idx 0,2,3) and Ordinal for district (idx 1)
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat_oh",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                [0, 2, 3],
            ),
            (
                "district",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                [1],
            ),
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols_idx,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("prep", preprocessor), ("model", model)])


def combine_features(X_cat, X_num):
    return np.hstack([X_cat, X_num.astype(object)])


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def save_modeling_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def plot_actual_vs_predicted(y_true, y_pred, path: Path) -> None:
    plt.figure(figsize=(6, 6))
    # subsample for readability
    idx = np.arange(len(y_true))
    if len(idx) > 8000:
        rng = np.random.default_rng(42)
        idx = rng.choice(idx, size=8000, replace=False)
    plt.scatter(y_true[idx], y_pred[idx], s=6, alpha=0.25, color="#2c7fb8")
    lim = max(np.max(y_true), np.max(y_pred))
    plt.plot([0, lim], [0, lim], "k--", linewidth=1)
    plt.xlabel("Actual yield (t/ha)")
    plt.ylabel("Predicted yield (t/ha)")
    plt.title("Actual vs Predicted Yield")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def plot_model_comparison(metrics: dict, path: Path) -> None:
    names = list(metrics.keys())
    mae = [metrics[n]["MAE"] for n in names]
    rmse = [metrics[n]["RMSE"] for n in names]
    r2 = [metrics[n]["R2"] for n in names]
    x = np.arange(len(names))
    width = 0.25
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.bar(x - width, mae, width, label="MAE (t/ha)", color="#66c2a5")
    ax1.bar(x, rmse, width, label="RMSE (t/ha)", color="#fc8d62")
    ax1.set_ylabel("Error (tonnes/ha)")
    ax2 = ax1.twinx()
    ax2.bar(x + width, r2, width, label="R²", color="#8da0cb")
    ax2.set_ylabel("R²")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15)
    ax1.set_title("Model comparison")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_feature_importance(pipeline, cat_cols, num_cols, path: Path, csv_path: Path) -> None:
    model = pipeline.named_steps["model"]
    prep = pipeline.named_steps["prep"]
    if not hasattr(model, "feature_importances_"):
        return
    # Reconstruct feature names
    oh = prep.named_transformers_["cat_oh"]
    oh_names = list(oh.get_feature_names_out(["state", "crop", "season"]))
    feat_names = oh_names + ["district_ord"] + num_cols
    importances = model.feature_importances_
    # Aggregate one-hot groups for readability
    grouped = defaultdict(float)
    for name, imp in zip(feat_names, importances):
        if name.startswith("state_"):
            grouped["state_*"] += imp
        elif name.startswith("crop_"):
            grouped["crop_*"] += imp
        elif name.startswith("season_"):
            grouped["season_*"] += imp
        else:
            grouped[name] += imp
    items = sorted(grouped.items(), key=lambda x: x[1], reverse=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature", "importance"])
        for name, imp in items:
            w.writerow([name, f"{imp:.8f}"])
    top = items[:15]
    plt.figure(figsize=(8, 5))
    plt.barh([t[0] for t in top][::-1], [t[1] for t in top][::-1], color="#2c7fb8")
    plt.xlabel("Random Forest importance")
    plt.title("Feature importance (grouped categoricals)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    rows, join_meta = build_modeling_table()
    Xdict, y, years, cat_cols, num_cols, meta_rows, usable = rows_to_xy(rows)
    records = dict_cols_to_matrix(Xdict, cat_cols + num_cols)

    # Chronological split
    train_mask = years <= TRAIN_YEAR_MAX
    test_mask = years >= TEST_YEAR_MIN
    if train_mask.sum() == 0 or test_mask.sum() == 0:
        raise SystemExit("Chronological split produced empty train or test set.")

    train_records = [r for r, m in zip(records, train_mask) if m]
    test_records = [r for r, m in zip(records, test_mask) if m]
    y_train = y[train_mask]
    y_test = y[test_mask]
    meta_test = [m for m, flag in zip(meta_rows, test_mask) if flag]

    X_cat_tr, X_num_tr = make_xy_arrays(train_records, cat_cols, num_cols)
    X_cat_te, X_num_te = make_xy_arrays(test_records, cat_cols, num_cols)
    X_train = combine_features(X_cat_tr, X_num_tr)
    X_test = combine_features(X_cat_te, X_num_te)

    # Persist modeling table (features used; no production/area)
    model_table_path = PROCESSED / "crop_yield_modeling_table.csv"
    save_modeling_csv(usable, model_table_path)

    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(
            max_depth=12, min_samples_leaf=50, random_state=42
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=100,
            max_depth=16,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=42,
        ),
    }

    metrics = {}
    predictions = {}
    fitted = {}
    for name, est in models.items():
        print(f"Training {name}...")
        pipe = build_pipeline(est)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        metrics[name] = evaluate(y_test, pred)
        predictions[name] = pred
        fitted[name] = pipe
        print(
            f"  MAE={metrics[name]['MAE']:.4f} RMSE={metrics[name]['RMSE']:.4f} "
            f"R2={metrics[name]['R2']:.4f}"
        )

    best_name = max(metrics, key=lambda n: metrics[n]["R2"])
    best_pipe = fitted[best_name]
    print(f"Best model by R²: {best_name}")

    # Save best model + preprocessing pipeline
    model_path = MODELS / "best_crop_yield_model.pkl"
    artifact = {
        "pipeline": best_pipe,
        "model_name": best_name,
        "features_categorical": cat_cols,
        "features_numeric": num_cols,
        "target": "yield_tonnes_ha",
        "target_unit": "tonnes/hectare",
        "max_yield_filter_t_ha": MAX_YIELD_T_HA,
        "train_year_max": TRAIN_YEAR_MAX,
        "test_year_min": TEST_YEAR_MIN,
        "metrics": metrics[best_name],
        "state_code_map": STATE_CODE_MAP,
    }
    joblib.dump(artifact, model_path)

    # Metrics CSV
    with (RESULTS / "model_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "MAE_t_per_ha", "RMSE_t_per_ha", "R2"])
        for name, m in metrics.items():
            w.writerow([name, f"{m['MAE']:.6f}", f"{m['RMSE']:.6f}", f"{m['R2']:.6f}"])

    # Predictions CSV (best model)
    with (RESULTS / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "state",
                "district",
                "crop",
                "season",
                "year_start",
                "agri_year",
                "actual_yield_t_ha",
                "predicted_yield_t_ha",
            ]
        )
        for meta, pred in zip(meta_test, predictions[best_name]):
            w.writerow(
                [
                    meta["state"],
                    meta["district"],
                    meta["crop"],
                    meta["season"],
                    meta["year_start"],
                    meta["agri_year"],
                    f"{meta['yield_tonnes_ha']:.6f}",
                    f"{float(pred):.6f}",
                ]
            )

    plot_actual_vs_predicted(y_test, predictions[best_name], RESULTS / "actual_vs_predicted.png")
    plot_model_comparison(metrics, RESULTS / "model_comparison.png")
    if best_name == "RandomForest":
        plot_feature_importance(
            best_pipe,
            cat_cols,
            num_cols,
            RESULTS / "feature_importance.png",
            RESULTS / "feature_importance.csv",
        )
    else:
        # still export RF importance if RF was trained
        plot_feature_importance(
            fitted["RandomForest"],
            cat_cols,
            num_cols,
            RESULTS / "feature_importance.png",
            RESULTS / "feature_importance.csv",
        )

    run_summary = {
        "join_meta": join_meta,
        "n_rows_modeling": int(len(y)),
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "train_year_max": TRAIN_YEAR_MAX,
        "test_year_min": TEST_YEAR_MIN,
        "features_categorical": cat_cols,
        "features_numeric": num_cols,
        "target": "yield_tonnes_ha",
        "target_unit": "tonnes/hectare",
        "excluded_leakage_features": ["area_ha", "production_tonnes"],
        "metrics": metrics,
        "best_model": best_name,
        "model_path": str(model_path.relative_to(ROOT)).replace("\\", "/"),
        "modeling_table": str(model_table_path.relative_to(ROOT)).replace("\\", "/"),
    }
    with (RESULTS / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2)

    print("\n=== SUMMARY ===")
    print(json.dumps(run_summary, indent=2))
    print("Artifacts written under ml/models and ml/results")


if __name__ == "__main__":
    main()
