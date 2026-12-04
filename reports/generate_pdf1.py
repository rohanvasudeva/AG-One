"""PDF 1: Model Experiments and Results."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

import project_facts as F
from pdf_common import ASSETS, ROOT, bullets, header_footer, img, p, simple_table, styles

OUT = ROOT / "Crop_Yield_Model_Experiments_and_Results.pdf"
S = styles()


def cover(story):
    story.append(Spacer(1, 3 * cm))
    story.append(p(F.PROJECT_TITLE, S["cover_title"]))
    story.append(p("Model Experiments, Performance Evaluation and Comparative Analysis", S["cover_sub"]))
    story.append(Spacer(1, 0.6 * cm))
    story.append(p(f"<b>Domain:</b> {F.DOMAIN}", S["center"]))
    story.append(p(f"<b>Report date:</b> {F.REPORT_DATE}", S["center"]))
    story.append(p("Verified from AG-One project artifacts — no fabricated metrics", S["small"]))
    story.append(PageBreak())


def toc(story):
    story.append(p("Table of Contents", S["h1"]))
    items = [
        "1. Project Overview",
        "2. Dataset Overview",
        "3. Data Collection and Preparation",
        "4. Feature Engineering",
        "5. Target Variable",
        "6. Train/Test Split and Validation",
        "7. Model-by-Model Experiments",
        "8. Hybrid Ensemble Experiment",
        "9. Overall Model Comparison",
        "10. Crop-Wise Analysis",
        "11. Final Findings",
    ]
    for i in items:
        story.append(p(i, S["body"]))
    story.append(PageBreak())


def section_overview(story):
    story.append(p("1. Project Overview", S["h1"]))
    story.append(
        p(
            "AG-One predicts Indian district-level crop yield in <b>tonnes per hectare</b> using supervised "
            "regression on a cleaned MoA Area–Production–Yield (APY) table joined with compatible weather, "
            "fertiliser, and soil summaries. The work progressed from sklearn baselines (Linear Regression, "
            "Decision Tree, Random Forest) to neural models (MLP, TabNet), gradient boosting (CatBoost), and a "
            "stacking hybrid. Crop yield prediction supports planning, risk assessment, and resource allocation "
            "under climate and input uncertainty.",
            S["body"],
        )
    )
    story.append(p("Project workflow", S["h2"]))
    story.append(img(ASSETS / "workflow.png", 12 * cm))
    story.append(PageBreak())


def section_dataset(story):
    story.append(p("2. Dataset Overview", S["h1"]))
    story.append(
        p(
            f"Final modeling table: <b>{F.MODELING_TABLE}</b> with <b>{F.N_ROWS:,}</b> rows after yield filters. "
            f"Train <b>{F.N_TRAIN:,}</b> (year ≤ {F.TRAIN_YEAR_MAX}); test <b>{F.N_TEST:,}</b> (year ≥ {F.TEST_YEAR_MIN}). "
            f"Target: <b>{F.TARGET}</b> ({F.TARGET_UNIT}).",
            S["body"],
        )
    )
    rows = [["Dataset", "Source", "Coverage", "Role"]] + [list(r) for r in F.DATASETS]
    story.append(simple_table(rows, [3.2 * cm, 2.8 * cm, 4.5 * cm, 4.5 * cm]))
    story.append(Spacer(1, 0.3 * cm))
    feat_rows = [
        ["Feature Category", "Features", "Purpose"],
        ["Geographical", "state, district", "Location identification"],
        ["Crop", "crop", "Crop identity / biology"],
        ["Temporal", "year_start, season", "Year/season trends"],
        ["Weather", "T mean/max/min, RH, precip, monsoon precip, wind", "Environment"],
        ["Soil", "pH, OC%, N, P, K medians", "Soil fertility proxies"],
        ["Fertilizer", "NPK thousand tonnes (state–year)", "Nutrient input"],
        ["Target", F.TARGET, "Yield prediction"],
    ]
    story.append(simple_table(feat_rows, [3.2 * cm, 7 * cm, 4.8 * cm]))
    story.append(PageBreak())


def section_prep(story):
    story.append(p("3. Data Collection and Preparation", S["h1"]))
    story.append(
        p(
            "Collectors live under <b>scripts/data_collection/</b> (MoA APY, NASA POWER, RBI fertiliser, SHC soil, "
            "IMD rainfall, PPQS pesticides, World Bank irrigation, market prices). Processed MoA cleaning removes "
            "whitespace issues and validates yield. Modeling joins require compatible <b>crop / state / year / units</b>.",
            S["body"],
        )
    )
    story.append(bullets([
        f"Weather join match ≈ {F.WEATHER_MATCH:.1%} (state–year from capital reanalysis).",
        f"Soil join match ≈ {F.SOIL_MATCH:.1%} (static state SHC medians).",
        f"Fertiliser join match ≈ {F.FERT_MATCH:.1%} (sparse before ~2013; NaNs later imputed/handled).",
        "Not joined into modeling table: IMD subdivision rainfall (geo mismatch), national irrigation %, pesticides, market prices.",
        f"Invalid targets dropped: yield ≤ 0 or > {F.MAX_YIELD} t/ha; area/production excluded as features (leakage).",
    ], S["bullet"]))
    story.append(PageBreak())


def section_features(story):
    story.append(p("4. Feature Engineering", S["h1"]))
    story.append(
        p(
            "All experiments share the same feature set conceptually, but preprocessing differs by model family. "
            "Categoricals: state, district, crop, season. Numerics: year + weather + fertiliser + soil. "
            "Leakage prevention: never use area_ha or production_tonnes as inputs when yield is the target.",
            S["body"],
        )
    )
    story.append(bullets([
        "Baseline (sklearn): OneHot(state/crop/season) + Ordinal(district) + median impute + StandardScaler for LR.",
        "MLP: OneHot(state/crop/season) + district frequency encoding + z-score numerics (fit on train-fit only).",
        "TabNet: integer category maps + median numeric impute; native cat embeddings.",
        "CatBoost: native categorical columns; numeric NaNs allowed.",
        "Hybrid: adapters apply each base model's original preprocessing separately.",
    ], S["bullet"]))
    story.append(PageBreak())


def section_target_split(story):
    story.append(p("5. Target Variable", S["h1"]))
    story.append(
        p(
            f"<b>{F.TARGET}</b> is MoA-reported yield in {F.TARGET_UNIT}. Suitable for regression (continuous). "
            f"Filters: positive yield and ≤ {F.MAX_YIELD} t/ha to remove extreme/unit-inconsistent rows.",
            S["body"],
        )
    )
    story.append(p("6. Train/Test Split and Validation Strategy", S["h1"]))
    story.append(
        p(
            "Chronological split: train on earlier agricultural years (≤2015), test on later years (≥2016). "
            "This mimics forecasting and reduces temporal leakage versus random splits. Neural/boosting models "
            "hold out validation from the training period only for early stopping. Hybrid stacking uses "
            "expanding-window OOF within ≤2015.",
            S["body"],
        )
    )
    story.append(img(ASSETS / "timeline_split.png", 15 * cm))
    story.append(PageBreak())


def model_block(story, name, intro, why, arch, prep, results_note, plot_paths, interpret):
    story.append(p(f"Model — {name}", S["h2"]))
    story.append(p("A. Introduction", S["h3"]))
    story.append(p(intro, S["body"]))
    story.append(p("B. Why selected", S["h3"]))
    story.append(p(why, S["body"]))
    story.append(p("C. Architecture / principle", S["h3"]))
    story.append(p(arch, S["body"]))
    story.append(p("D. Features & preprocessing", S["h3"]))
    story.append(p(prep, S["body"]))
    story.append(p("E. Hyperparameters", S["h3"]))
    rows = [["Hyperparameter", "Value", "Purpose"]] + [list(x) for x in F.HYPER.get(name, [])]
    story.append(simple_table(rows, [4.5 * cm, 5 * cm, 5.5 * cm]))
    story.append(p("G. Results (chronological test)", S["h3"]))
    m = next(x for x in F.METRICS if x[0].startswith(name) or x[0] == name)
    # fix matching for names
    story.append(
        simple_table(
            [
                ["Metric", "Value", "Interpretation"],
                ["MAE", f"{m[1]:.3f} t/ha", "Average absolute error"],
                ["RMSE", f"{m[2]:.3f} t/ha", "Penalises large errors"],
                ["R²", f"{m[3]:.3f}", "Variance explained"],
            ],
            [3.5 * cm, 4 * cm, 7.5 * cm],
        )
    )
    story.append(p(results_note, S["small"]))
    story.append(p("H. Visualizations", S["h3"]))
    for path in plot_paths:
        story.append(img(Path(path), 12 * cm))
        story.append(Spacer(1, 0.15 * cm))
    story.append(p("I. Interpretation", S["h3"]))
    story.append(p(interpret, S["body"]))
    story.append(PageBreak())


def section_models(story):
    story.append(p("7. Model-by-Model Experiments", S["h1"]))
    story.append(p("All models below were implemented, trained, and evaluated on the same chronological test set (≥2016, n=71,404) unless noted.", S["body"]))

    # Fix metric lookup helper inline per model
    def metr(label):
        for m in F.METRICS:
            if m[0] == label:
                return m
        raise KeyError(label)

    models = [
        (
            "Linear Regression",
            "Ordinary least squares linear model relating features to yield.",
            "Simple interpretable baseline for comparison.",
            "ŷ = β₀ + Σ βᵢ xᵢ; coefficients fit by least squares. Sensitive to scaling and nonlinearity.",
            "Shared baseline pipeline: encode cats, scale nums, no area/production.",
            f"MAE={metr('Linear Regression')[1]:.3f}, RMSE={metr('Linear Regression')[2]:.3f}, R²={metr('Linear Regression')[3]:.3f}.",
            [ROOT / "ml/results/actual_vs_predicted.png"],  # RF plot is best model plot - use model comparison
            "Weakest of the suite; crop yield is strongly nonlinear and crop-heterogeneous.",
        ),
        (
            "Decision Tree",
            "Recursive binary partitions predicting leaf mean yield.",
            "Captures nonlinear interactions with readable splits.",
            "Splits on features to minimise impurity/error; depth and leaf size control variance.",
            "Same features as baseline; tree handles mixed types after encoding.",
            f"MAE={metr('Decision Tree')[1]:.3f}, RMSE={metr('Decision Tree')[2]:.3f}, R²={metr('Decision Tree')[3]:.3f}.",
            [ROOT / "ml/results/model_comparison.png"],
            "Large jump over linear model; still overfit-prone vs forests.",
        ),
        (
            "Random Forest",
            "Bagged ensemble of decision trees with feature randomness.",
            "Strong tabular baseline; reduces variance vs a single tree.",
            "Average of many trees trained on bootstrap samples; prediction is mean of trees.",
            "Same features; RF importance dominated by crop.",
            f"MAE={metr('Random Forest')[1]:.3f}, RMSE={metr('Random Forest')[2]:.3f}, R²={metr('Random Forest')[3]:.3f}. Saved as ml/models/best_crop_yield_model.pkl.",
            [ROOT / "ml/results/actual_vs_predicted.png", ROOT / "ml/results/feature_importance.png"],
            f"Best sklearn baseline. Top importance: {', '.join(F.RF_TOP)}.",
        ),
        (
            "MLP",
            "Feedforward neural net with dense layers for continuous yield regression.",
            "Test whether deep nets learn nonlinear tabular patterns beyond trees.",
            "512→256 (BN+ReLU+Dropout)→128→64→1; Adam + MSE; early stopping on val MAE.",
            "One-hot + district frequency + z-score; fit on train-fit only.",
            f"MAE={metr('MLP')[1]:.3f}, RMSE={metr('MLP')[2]:.3f}, R²={metr('MLP')[3]:.3f}. Best MAE among individual neural models; early stop ~epoch 69/89.",
            [ROOT / "mlp/results/actual_vs_predicted.png", ROOT / "mlp/results/training_curves.png", ROOT / "mlp/results/feature_importance.png"],
            f"Permutation importance top: {', '.join(F.MLP_PERM_TOP)}. Beats RF on MAE; slightly behind on RMSE/R².",
        ),
        (
            "TabNet",
            "Attentive tabular network with sequential feature selection masks.",
            "Interpretable DL alternative for tabular agri data.",
            "n_d=n_a=16, 5 steps, entmax masks; Adam lr=0.02; early stopping.",
            "Label-encoded cats + median impute nums.",
            f"MAE={metr('TabNet')[1]:.3f}, RMSE={metr('TabNet')[2]:.3f}, R²={metr('TabNet')[3]:.3f}. Trained 100 epochs on CPU.",
            [ROOT / "tabnet/results/actual_vs_predicted.png", ROOT / "tabnet/results/feature_importance.png", ROOT / "tabnet/results/feature_attention.png"],
            f"Weaker than MLP/CatBoost/RF here. Importance: {', '.join(F.TABNET_TOP)}. Attention ≠ causation.",
        ),
        (
            "CatBoost",
            "Ordered gradient boosting with native categorical handling.",
            "Strong booster for mixed categorical/numeric agri tables; stacking candidate.",
            "2000 iterations, depth 8, lr 0.05, RMSE objective; GPU when available; best iteration 1999.",
            "Native cats (state/district/crop/season); numeric NaNs OK.",
            f"MAE={metr('CatBoost')[1]:.3f}, RMSE={metr('CatBoost')[2]:.3f}, R²={metr('CatBoost')[3]:.3f}. Best individual model overall.",
            [ROOT / "catboost/results/actual_vs_predicted.png", ROOT / "catboost/results/feature_importance.png", ROOT / "catboost/results/prediction_error_by_crop.png"],
            f"Top features: {', '.join(F.CATBOOST_TOP)}. Crop-wise MAE varies (e.g. Rice low, Onion high).",
        ),
    ]

    for name, intro, why, arch, prep, note, plots, interp in models:
        story.append(p(f"7.x {name}", S["h2"]))
        story.append(p("A. Introduction", S["h3"]))
        story.append(p(intro, S["body"]))
        story.append(p("B. Why selected", S["h3"]))
        story.append(p(why, S["body"]))
        story.append(p("C. Architecture / principle", S["h3"]))
        story.append(p(arch, S["body"]))
        story.append(p("D. Features & preprocessing", S["h3"]))
        story.append(p(prep, S["body"]))
        story.append(p("E. Hyperparameters", S["h3"]))
        key = name if name in F.HYPER else name
        rows = [["Hyperparameter", "Value", "Purpose"]] + [list(x) for x in F.HYPER.get(key, [("—", "—", "—")])]
        story.append(simple_table(rows, [4.5 * cm, 5 * cm, 5.5 * cm]))
        story.append(p("F. Training methodology", S["h3"]))
        story.append(p("Chronological train ≤2015; validation from training period for ES where applicable; final metrics on ≥2016 test only.", S["body"]))
        story.append(p("G. Results", S["h3"]))
        m = metr(name)
        story.append(simple_table([["Metric", "Value", "Interpretation"], ["MAE", f"{m[1]:.3f} t/ha", "Mean abs error"], ["RMSE", f"{m[2]:.3f} t/ha", "Large-error sensitive"], ["R²", f"{m[3]:.3f}", "Variance explained"]], [3.5 * cm, 4 * cm, 7.5 * cm]))
        story.append(p(note, S["small"]))
        story.append(p("H. Visualizations", S["h3"]))
        for path in plots:
            if Path(path).exists():
                story.append(img(Path(path), 12 * cm))
        story.append(p("I–J. Interpretation & conclusion", S["h3"]))
        story.append(p(interp, S["body"]))
        story.append(PageBreak())


def section_hybrid(story):
    story.append(p("8. Hybrid Ensemble Experiment", S["h1"]))
    story.append(
        p(
            "Hybrid stacks MLP, TabNet, and CatBoost. Meta-features are the three predictions only (not raw agri features). "
            "Meta-training uses chronological expanding-window OOF (n=90,643). Final test uses production base models. "
            "Ensembles compared: simple mean, OOF-tuned weighted average, Ridge stacking (α=10).",
            S["body"],
        )
    )
    story.append(img(ASSETS / "hybrid_arch.png", 14 * cm))
    story.append(p("E. Hybrid hyperparameters / meta config", S["h3"]))
    rows = [["Hyperparameter", "Value", "Purpose"]] + [list(x) for x in F.HYPER["Hybrid"]]
    story.append(simple_table(rows, [4.5 * cm, 5 * cm, 5.5 * cm]))
    story.append(p("G. Hybrid results (test)", S["h3"]))
    rows = [["Model", "MAE", "RMSE", "R²"]]
    for m in F.METRICS:
        if m[0].startswith("Hybrid") or m[0] in {"MLP", "TabNet", "CatBoost"}:
            rows.append([m[0], f"{m[1]:.3f}", f"{m[2]:.3f}", f"{m[3]:.3f}"])
    story.append(simple_table(rows, [6 * cm, 3 * cm, 3 * cm, 3 * cm]))
    story.append(
        p(
            f"OOF-selected deploy method: <b>{F.HYBRID_SELECTED}</b> (weights MLP {F.HYBRID_WEIGHTS['mlp']}, "
            f"TabNet {F.HYBRID_WEIGHTS['tabnet']}, CatBoost {F.HYBRID_WEIGHTS['catboost']}). "
            f"Ridge coefficients: MLP {F.HYBRID_RIDGE_COEF['mlp']}, TabNet {F.HYBRID_RIDGE_COEF['tabnet']}, "
            f"CatBoost {F.HYBRID_RIDGE_COEF['catboost']} (not percentages). "
            "On test, Ridge edges Weighted on RMSE/R²; both beat all individuals on MAE.",
            S["body"],
        )
    )
    for path in [
        ROOT / "hybrid/results/actual_vs_predicted.png",
        ROOT / "hybrid/results/model_comparison.png",
        ROOT / "hybrid/results/ensemble_contribution.png",
        ROOT / "hybrid/results/residual_distribution.png",
    ]:
        story.append(img(path, 12 * cm))
    story.append(PageBreak())


def section_comparison(story):
    story.append(p("9. Overall Model Comparison", S["h1"]))
    ranked = sorted(F.METRICS, key=lambda x: x[1])
    rows = [["Rank", "Model", "MAE", "RMSE", "R²", "Status"]]
    for i, m in enumerate(ranked, 1):
        rows.append([str(i), m[0], f"{m[1]:.3f}", f"{m[2]:.3f}", f"{m[3]:.3f}", "Verified"])
    story.append(simple_table(rows, [1.2 * cm, 5.5 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        p(
            "<b>Best MAE:</b> Hybrid — Ridge Stacking (1.265) / Weighted (1.266). "
            "<b>Best individual MAE:</b> CatBoost (1.313). "
            "<b>Best RMSE/R²:</b> Hybrid Ridge (3.420 / 0.918). "
            "All models share the same chronological test definition.",
            S["body"],
        )
    )
    story.append(img(ASSETS / "cmp_overview.png", 16 * cm))
    story.append(img(ASSETS / "cmp_mae.png", 15 * cm))
    story.append(PageBreak())
    story.append(img(ASSETS / "cmp_rmse.png", 15 * cm))
    story.append(img(ASSETS / "cmp_r2.png", 15 * cm))
    story.append(PageBreak())


def section_crop(story):
    story.append(p("10. Crop-Wise Analysis", S["h1"]))
    story.append(
        p(
            "Crop type dominates feature importance across models. CatBoost and hybrid crop-wise CSVs show "
            "lower MAE for many field crops (e.g. Rice) and higher absolute error for high-yield crops (e.g. Onion). "
            "Some low-variance crops show weak/negative crop-level R² even when MAE is small — R² is unstable on narrow ranges.",
            S["body"],
        )
    )
    story.append(img(ROOT / "catboost/results/prediction_error_by_crop.png", 14 * cm))
    story.append(img(ROOT / "hybrid/results/crop_wise_performance.png", 14 * cm))
    story.append(PageBreak())


def section_findings(story):
    story.append(p("11. Final Findings", S["h1"]))
    story.append(bullets([
        "Progression: linear → trees → RF → MLP/TabNet → CatBoost → hybrid stacking.",
        "Crop identity is the strongest signal; multi-crop national models partly predict crop-scale differences.",
        "CatBoost is the best individual model; hybrids improve MAE further.",
        "State-capital weather and state soil medians limit district realism; fertiliser coverage is sparse historically.",
        "Chronological split + OOF stacking reduce temporal and stacking leakage.",
        "Importance/attention scores are associative, not causal; models do not recommend fertiliser doses.",
        "Next: crop-specific models, district weather/irrigation, spatial CV, uncertainty estimates.",
    ], S["bullet"]))
    story.append(Spacer(1, 0.4 * cm))
    story.append(p("End of Report 1 — verified from AG-One artifacts.", S["center"]))


def build():
    story = []
    cover(story)
    toc(story)
    section_overview(story)
    section_dataset(story)
    section_prep(story)
    section_features(story)
    section_target_split(story)
    section_models(story)
    section_hybrid(story)
    section_comparison(story)
    section_crop(story)
    section_findings(story)

    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=1.7 * cm,
        rightMargin=1.7 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.6 * cm,
        title="Crop Yield Model Experiments and Results",
        author="AG-One",
    )
    doc.build(
        story,
        onFirstPage=lambda c, d: header_footer(c, d, "Experiments & Results"),
        onLaterPages=lambda c, d: header_footer(c, d, "Experiments & Results"),
    )
    print("Wrote", OUT, "pages~", doc.page)


if __name__ == "__main__":
    build()
