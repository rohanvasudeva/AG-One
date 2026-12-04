"""Clip unstable OOF TabNet outliers and refit meta-learner (no OOF retrain)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

_ROOT = Path(__file__).resolve().parents[1]
sys.path = [p for p in sys.path if Path(p).resolve() != _ROOT.resolve()] + [str(_ROOT)]

from hybrid.adapters import CatBoostAdapter, MLPAdapter, TabNetAdapter
from hybrid.train import (
    evaluate,
    learn_weights,
    load_prior_metrics,
    plot_actual_vs_pred,
    plot_coefficients,
    plot_crop_wise,
    plot_model_comparison,
    plot_residuals,
    select_ridge_alpha,
)

ROOT = _ROOT
RESULTS = ROOT / "hybrid" / "results"
MODELS = ROOT / "hybrid" / "models"
MAX_YIELD = 100.0


def main() -> None:
    oof = pd.read_csv(RESULTS / "oof_predictions.csv")
    for c in ["mlp_pred", "tabnet_pred", "catboost_pred"]:
        oof[c] = oof[c].clip(0, MAX_YIELD)
    oof.to_csv(RESULTS / "oof_predictions.csv", index=False)

    X = oof[["mlp_pred", "tabnet_pred", "catboost_pred"]].to_numpy(dtype=float)
    y = oof["actual_yield_t_ha"].to_numpy(dtype=float)
    years = oof["year_start"].to_numpy(dtype=int)
    best_alpha, alpha_scores = select_ridge_alpha(X, y, years, [0.1, 1.0, 10.0], 42)
    ridge = Ridge(alpha=best_alpha)
    ridge.fit(X, y)
    weights = learn_weights(X, y)
    oof_metrics = {
        "mean": evaluate(y, X.mean(axis=1)),
        "weighted": evaluate(y, X @ weights),
        "ridge": evaluate(y, ridge.predict(X)),
    }
    selected = min(oof_metrics, key=lambda k: oof_metrics[k]["MAE"])
    print("OOF after clip", oof_metrics)
    print("selected", selected, "alpha", best_alpha, "weights", weights)

    df = pd.read_csv(ROOT / "data" / "processed" / "crop_yield_modeling_table.csv")
    df = df[(df["yield_tonnes_ha"] > 0) & (df["yield_tonnes_ha"] <= MAX_YIELD)]
    test = df[df["year_start"] >= 2016].reset_index(drop=True)
    mlp, tab, cat = MLPAdapter(ROOT), TabNetAdapter(ROOT), CatBoostAdapter(ROOT)
    p_mlp = np.clip(mlp.predict(test), 0, MAX_YIELD)
    p_tab = np.clip(tab.predict(test), 0, MAX_YIELD)
    p_cat = np.clip(cat.predict(test), 0, MAX_YIELD)
    y_test = test["yield_tonnes_ha"].to_numpy(dtype=float)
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
    for k, v in metrics_map.items():
        print(k, v)

    coef = pd.DataFrame(
        {
            "base_model": ["mlp", "tabnet", "catboost"],
            "coefficient": ridge.coef_.tolist(),
            "intercept": [ridge.intercept_] * 3,
            "ridge_alpha": [best_alpha] * 3,
            "weighted_avg_weight": weights.tolist(),
        }
    )
    coef.to_csv(RESULTS / "meta_learner_coefficients.csv", index=False)
    cfg = json.loads((ROOT / "hybrid" / "config.json").read_text(encoding="utf-8"))
    joblib.dump(
        {
            "ridge": ridge,
            "weights": weights,
            "selected_method": selected,
            "ridge_alpha": best_alpha,
            "alpha_scores_oof": alpha_scores,
            "oof_metrics": oof_metrics,
            "base_model_paths": cfg["final_base_models"],
            "pred_clip": [0, MAX_YIELD],
        },
        MODELS / "meta_learner.pkl",
    )

    prior = load_prior_metrics()
    with (RESULTS / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        f.write("model,MAE_t_per_ha,RMSE_t_per_ha,R2\n")
        for name, mae, rmse, r2 in prior:
            if name in {"MLP", "TabNet", "CatBoost"}:
                continue
            f.write(f"{name},{mae:.6f},{rmse:.6f},{r2:.6f}\n")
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

    pred = test[["state", "district", "crop", "season", "year_start", "agri_year"]].copy()
    pred["actual_yield_t_ha"] = y_test
    pred["mlp_pred"] = p_mlp
    pred["tabnet_pred"] = p_tab
    pred["catboost_pred"] = p_cat
    pred["mean_pred"] = p_mean
    pred["weighted_pred"] = p_w
    pred["ridge_pred"] = p_ridge
    pred["hybrid_final_pred"] = p_final
    pred["hybrid_residual"] = p_final - y_test
    pred["base_disagreement_std"] = X_test.std(axis=1)
    pred.to_csv(RESULTS / "predictions.csv", index=False)

    rows = []
    crops = test["crop"]
    for crop, idx in crops.groupby(crops).groups.items():
        idx = list(idx)
        if len(idx) < 50:
            continue
        rows.append(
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
    crop_df = pd.DataFrame(rows).sort_values("n_test", ascending=False)
    crop_df.to_csv(RESULTS / "crop_wise_metrics.csv", index=False)

    plot_actual_vs_pred(
        y_test,
        p_final,
        RESULTS / "actual_vs_predicted.png",
        f"Hybrid ({selected}): Actual vs Predicted",
    )
    plot_residuals(y_test, p_final, RESULTS / "residual_distribution.png")
    plot_model_comparison(metrics_map, RESULTS / "model_comparison.png")
    plot_crop_wise(crop_df, RESULTS / "crop_wise_performance.png")
    plot_coefficients(coef, RESULTS / "ensemble_contribution.png")

    meta = {
        "selected_method": selected,
        "ridge_alpha": best_alpha,
        "weights": weights.tolist(),
        "oof_ensemble_metrics": oof_metrics,
        "test_metrics": metrics_map,
        "n_oof_records": int(len(oof)),
        "pred_clip_t_ha": [0, MAX_YIELD],
        "note": "OOF/base preds clipped to [0,100] before meta/ensemble due to rare TabNet OOF blow-ups",
    }
    (MODELS / "hybrid_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Repaired artifacts OK")


if __name__ == "__main__":
    main()
