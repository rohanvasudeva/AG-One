"""PDF 2: Project Explanation and Viva Guide."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer

import project_facts as F
from pdf_common import ASSETS, ROOT, bullets, header_footer, img, p, simple_table, styles
from viva_qa import QA

OUT = ROOT / "Crop_Yield_Project_Explanation_and_Viva_Guide.pdf"
S = styles()


def cover(story):
    story.append(Spacer(1, 2.8 * cm))
    story.append(p(F.PROJECT_TITLE, S["cover_title"]))
    story.append(p("Project Explanation and Viva Preparation Guide", S["cover_sub"]))
    story.append(p(f"Domain: {F.DOMAIN}", S["center"]))
    story.append(p(f"Date: {F.REPORT_DATE}", S["center"]))
    story.append(p("For viva, faculty review, and technical interviews — based on verified AG-One implementation", S["small"]))
    story.append(PageBreak())


def build():
    story = []
    cover(story)

    story.append(p("1. Project Introduction", S["h1"]))
    story.append(
        p(
            "AG-One is a supervised regression project that estimates Indian crop yield (tonnes/hectare) from district MoA APY "
            "records combined with weather, fertiliser, and soil features. We compare classical ML, neural nets, CatBoost, and a stacking hybrid.",
            S["body"],
        )
    )
    story.append(p("Speakable explanations", S["h2"]))
    story.append(p("<b>30 seconds:</b> I built models to predict crop yield in tonnes per hectare for India using MoA data plus weather and soil. I compared Random Forest, MLP, TabNet, CatBoost, and a hybrid ensemble on a future-year test split.", S["body"]))
    story.append(p("<b>1 minute:</b> Starting from cleaned MoA district APY, I joined NASA POWER weather, RBI fertiliser, and SHC soil where keys matched. I trained baselines then MLP, TabNet, and CatBoost, always testing on years ≥2016. CatBoost was best alone; a stacking hybrid with OOF predictions improved MAE further.", S["body"]))
    story.append(p("<b>2 minutes (technical):</b> Target is yield_tonnes_ha; I exclude area and production to avoid leakage. Chronological split: ≤2015 train, ≥2016 test (71,404 rows). Preprocessing is model-specific. Hybrid uses expanding-window OOF (90,643 rows) and Ridge/weighted ensembling. Verified best MAE ≈1.265 t/ha (hybrid).", S["body"]))

    story.append(p("2. Problem Statement", S["h1"]))
    story.append(p("Yield varies with crop biology, region, season, weather, and nutrients. Surveys are costly; historical digital records enable learning. ML cannot replace agronomy, but it can provide scalable estimates and baselines.", S["body"]))

    story.append(p("3. Objectives (as implemented)", S["h1"]))
    story.append(bullets([
        "Collect verified Indian agri datasets (scripts/data_collection).",
        "Clean MoA APY and build a modeling table with compatible joins only.",
        "Train LR, DT, RF, MLP, TabNet, CatBoost fairly.",
        "Evaluate MAE/RMSE/R² on chronological test.",
        "Build OOF stacking hybrid and document limits.",
    ], S["bullet"]))

    story.append(p("4. Complete Project Workflow", S["h1"]))
    story.append(img(ASSETS / "workflow.png", 12 * cm))
    story.append(PageBreak())

    story.append(p("5. Dataset Explanation", S["h1"]))
    rows = [["Dataset", "Source", "Coverage", "Role"]] + [list(r) for r in F.DATASETS]
    story.append(simple_table(rows, [3.2 * cm, 2.8 * cm, 4.5 * cm, 4.5 * cm]))
    story.append(p(f"Final table rows: {F.N_ROWS:,}. Weather match ~{F.WEATHER_MATCH:.0%}, soil ~{F.SOIL_MATCH:.0%}, fertiliser ~{F.FERT_MATCH:.0%}.", S["body"]))

    story.append(p("6. Feature Explanation", S["h1"]))
    feat = [
        ["Feature", "Meaning", "Why it matters", "Type"],
        ["crop", "Crop cultivated", "Yield scales differ by crop", "Cat"],
        ["state", "State", "Regional systems & climate", "Cat"],
        ["district", "District", "Local conditions", "Cat"],
        ["season", "Season", "Kharif/Rabi regimes", "Cat"],
        ["year_start", "Year", "Technology/trend shifts", "Num"],
        ["weather_*", "T/RH/precip/wind", "Growth environment", "Num"],
        ["fertilizer_npk_*", "State NPK use", "Nutrient input proxy", "Num"],
        ["soil_*", "pH/OC/NPK medians", "Fertility proxy", "Num"],
        [F.TARGET, "Yield", "Prediction target", "Num"],
    ]
    story.append(simple_table(feat, [3.2 * cm, 3.5 * cm, 5 * cm, 2 * cm]))
    story.append(p("Not used as features (leakage): area_ha, production_tonnes. Collected but not joined: IMD subdivision rainfall, national irrigation, pesticides, market prices.", S["body"]))

    story.append(p("7. Data Preprocessing", S["h1"]))
    story.append(bullets([
        "Cleaning: trim MoA fields; drop invalid yields (≤0 or >100).",
        "Missing values: model-specific (median impute vs CatBoost native).",
        "Encoding: one-hot / ordinal / frequency / native cats.",
        "Scaling: StandardScaler/z-score for linear/MLP paths.",
        "Fit transforms on training data only.",
    ], S["bullet"]))
    story.append(PageBreak())

    story.append(p("8. Exploratory Notes", S["h1"]))
    story.append(p("Yield is multi-modal across crops. Feature importance consistently ranks crop first. Fertiliser sparsity and state weather/soil aggregation are visible data limits—not invented findings.", S["body"]))
    story.append(img(ASSETS / "timeline_split.png", 14 * cm))

    story.append(p("9. ML Fundamentals for This Project", S["h1"]))
    story.append(p("<b>Supervised regression</b> learns ŷ=f(x) from labeled yields. <b>Training</b> fits; <b>validation</b> guides early stopping; <b>test</b> (future years) estimates generalization. <b>Overfitting</b> memorizes; <b>underfitting</b> is too rigid. <b>Leakage</b> inflates scores dishonestly—prevented here via chronological split and excluding defining features.", S["body"]))

    story.append(p("10. Models Used (Educational Summary)", S["h1"]))
    for title, text in [
        ("Linear Regression", "Linear weighted sum; least squares; baseline MAE 2.719."),
        ("Decision Tree", "Recursive splits; depth 12; MAE 1.650."),
        ("Random Forest", "Bagged trees; MAE 1.417, R² 0.909."),
        ("MLP", "Dense net 512–64; Adam/MSE; MAE 1.321."),
        ("TabNet", "Attentive tabular net; MAE 1.679."),
        ("CatBoost", "Boosted trees + native cats; MAE 1.313 (best individual)."),
        ("Hybrid", "OOF stacking of MLP+TabNet+CatBoost; Weighted/Ridge MAE ≈1.265–1.266."),
    ]:
        story.append(p(title, S["h3"]))
        story.append(p(text, S["body"]))
    story.append(PageBreak())

    story.append(p("11. Evaluation Metrics", S["h1"]))
    story.append(p("MAE = (1/n) Σ |y−ŷ| (t/ha). RMSE = sqrt(mean squared error) (t/ha). R² = 1 − SSres/SStot (unitless). R²≠accuracy%.", S["body"]))
    rows = [["Model", "MAE", "RMSE", "R²"]] + [[m[0], f"{m[1]:.3f}", f"{m[2]:.3f}", f"{m[3]:.3f}"] for m in F.METRICS]
    story.append(simple_table(rows, [6 * cm, 3 * cm, 3 * cm, 3 * cm]))

    story.append(p("12. Model Comparison and Selection", S["h1"]))
    story.append(p("Same test set (≥2016). Best individual: CatBoost. Best ensemble RMSE/R²: Hybrid Ridge. OOF-selected deploy: Weighted. Prefer MAE for typical error; check RMSE for large misses.", S["body"]))
    story.append(img(ASSETS / "cmp_overview.png", 15 * cm))
    story.append(PageBreak())

    story.append(p("13. Hybrid Deep Dive", S["h1"]))
    story.append(img(ASSETS / "hybrid_arch.png", 13 * cm))
    story.append(bullets([
        "Pass features through MLP, TabNet, CatBoost with their own prep.",
        "Build OOF predictions with expanding windows (no future leakage).",
        "Train Ridge / learn non-negative weights on OOF only.",
        "Predict test with production base models; combine.",
        f"Weights ≈ MLP {F.HYBRID_WEIGHTS['mlp']}, TabNet {F.HYBRID_WEIGHTS['tabnet']}, CatBoost {F.HYBRID_WEIGHTS['catboost']}.",
        f"Ridge coef ≈ CatBoost {F.HYBRID_RIDGE_COEF['catboost']}, MLP {F.HYBRID_RIDGE_COEF['mlp']}, TabNet {F.HYBRID_RIDGE_COEF['tabnet']}.",
    ], S["bullet"]))

    story.append(p("14. Limitations", S["h1"]))
    story.append(bullets([
        "State-capital weather; state soil medians; sparse fertiliser history.",
        "Multi-crop pooling inflates global R² via crop scale.",
        "IMD rainfall/irrigation/pesticides not in modeling table.",
        "TabNet OOF instability mitigated by clipping to [0,100] t/ha.",
        "No causal claims; no fertiliser recommendations.",
    ], S["bullet"]))

    story.append(p("15. Future Improvements", S["h1"]))
    story.append(bullets([
        "District weather & irrigation; richer soil; satellite NDVI.",
        "Crop-specific models; LightGBM/XGBoost comparisons.",
        "SHAP; spatial/temporal CV; uncertainty quantification.",
        "Optional API/demo for inference only.",
    ], S["bullet"]))
    story.append(PageBreak())

    # Viva bank
    story.append(p("16. Viva Questions and Answers (≥100)", S["h1"]))
    story.append(p(f"Total prepared items in this bank: <b>{len(QA)}</b>. Answers are spoken-length and project-specific.", S["body"]))
    current = None
    for cat, q, a in QA:
        if cat != current:
            current = cat
            titles = {
                "A": "Category A — Project Introduction",
                "B": "Category B — Dataset and Data Collection",
                "C": "Category C — Agricultural Knowledge",
                "D": "Category D — Machine Learning Fundamentals",
                "E": "Category E — Linear Regression",
                "F": "Category F — Decision Tree",
                "G": "Category G — Random Forest",
                "H": "Category H — MLP and Neural Networks",
                "I": "Category I — TabNet",
                "J": "Category J — CatBoost",
                "K": "Category K — Hybrid and Ensemble Learning",
                "L": "Category L — Evaluation Metrics",
                "M": "Category M — Data Leakage and Validation",
                "N": "Category N — Results and Interpretation",
                "O": "Category O — Implementation and Tools",
                "P": "Category P — Difficult External Questions",
            }
            story.append(p(titles.get(cat, cat), S["h2"]))
        story.append(p(f"<b>Q:</b> {q}", S["q"]))
        story.append(p(f"<b>A:</b> {a}", S["a"]))
    story.append(PageBreak())

    # Quick revision
    story.append(p("17. Quick Viva Revision", S["h1"]))
    story.append(p("A. One-line definitions", S["h2"]))
    defs = [
        ("AI", "Systems that perform tasks associated with human intelligence."),
        ("Machine Learning", "Algorithms that learn patterns from data."),
        ("Deep Learning", "ML using multi-layer neural networks."),
        ("Supervised Learning", "Learn from labeled input–output pairs."),
        ("Regression", "Predict continuous targets."),
        ("MLP", "Feedforward dense neural network."),
        ("TabNet", "Attentive deep model for tabular data."),
        ("CatBoost", "Gradient boosting with native categorical handling."),
        ("Random Forest", "Bagged ensemble of decision trees."),
        ("Decision Tree", "Hierarchical split-based predictor."),
        ("Linear Regression", "Linear weighted feature combination."),
        ("Ensemble", "Combine multiple models."),
        ("Stacking", "Meta-model on base predictions."),
        ("Ridge", "Linear regression with L2 penalty."),
        ("MAE", "Mean absolute error (t/ha)."),
        ("RMSE", "Root mean squared error (t/ha)."),
        ("R²", "Variance explained vs mean baseline."),
        ("Overfitting", "Fits noise; poor generalization."),
        ("Underfitting", "Too simple to capture signal."),
        ("Data Leakage", "Illegal information used in training/eval."),
        ("Feature Engineering", "Building informative model inputs."),
        ("OOF", "Out-of-fold predictions for honest stacking."),
        ("Hyperparameter", "Training setting chosen before fit."),
        ("Epoch", "One pass over training data."),
        ("Batch", "Subset of samples per update."),
        ("Gradient Descent", "Iterative loss minimization via gradients."),
        ("Backpropagation", "Compute gradients through a network."),
        ("Dropout", "Randomly drop units while training."),
        ("ReLU", "Activation max(0,x)."),
        ("Attention (TabNet)", "Learned feature selection masks."),
    ]
    story.append(simple_table([["Term", "Definition"]] + [list(x) for x in defs], [4 * cm, 11 * cm]))
    story.append(PageBreak())

    story.append(p("B. Important formulas", S["h2"]))
    story.append(p("Linear: y = β0 + Σ βi xi. MAE = (1/n)Σ|yi−ŷi|. MSE = (1/n)Σ(yi−ŷi)². RMSE = √MSE. R² = 1 − SSres/SStot. Ridge: min ||y−Xβ||² + α||β||². Ensemble mean: (p1+p2+p3)/3.", S["body"]))

    story.append(p("C. Project numbers to memorize", S["h2"]))
    cheat = [
        ["Item", "Verified value"],
        ["Modeling rows", f"{F.N_ROWS:,}"],
        ["Train / Test", f"{F.N_TRAIN:,} / {F.N_TEST:,}"],
        ["Years", f"Train ≤{F.TRAIN_YEAR_MAX}; Test ≥{F.TEST_YEAR_MIN}"],
        ["Target", f"{F.TARGET} ({F.TARGET_UNIT})"],
        ["CatBoost", "MAE 1.313 · RMSE 3.545 · R² 0.911"],
        ["MLP", "MAE 1.321 · RMSE 3.637 · R² 0.907"],
        ["TabNet", "MAE 1.679 · RMSE 4.139 · R² 0.879"],
        ["RF", "MAE 1.417 · RMSE 3.589 · R² 0.909"],
        ["Hybrid Weighted", "MAE 1.266 · RMSE 3.468 · R² 0.915"],
        ["Hybrid Ridge", "MAE 1.265 · RMSE 3.420 · R² 0.918"],
        ["OOF records", f"{F.HYBRID_OOF_N:,}"],
        ["Best individual", "CatBoost"],
        ["Best ensemble (test RMSE/R²)", "Hybrid Ridge"],
        ["Deploy choice (OOF)", "Weighted average"],
    ]
    story.append(simple_table(cheat, [6 * cm, 9 * cm]))

    story.append(p("D. Ready-to-speak FAQ", S["h2"]))
    story.append(p("<b>Explain your project:</b> See 30s/1min answers in Section 1.", S["body"]))
    story.append(p("<b>Main contribution:</b> End-to-end reproducible Indian yield modeling with honest multi-model + hybrid evaluation and leakage controls.", S["body"]))
    story.append(p("<b>Best model:</b> CatBoost individually; hybrid improves further (Ridge/Weighted).", S["body"]))
    story.append(p("<b>Biggest challenge:</b> Compatible joins and coarse weather/soil geography.", S["body"]))
    story.append(p("<b>Biggest limitation:</b> State-level proxies and multi-crop pooling.", S["body"]))
    story.append(p("<b>What I learned:</b> Fair chronological evaluation, preprocessing discipline, and that ensembles help only with honest OOF stacking.", S["body"]))
    story.append(Spacer(1, 0.5 * cm))
    story.append(p("End of Viva Guide — study the metrics table and speak limits honestly.", S["center"]))

    doc = SimpleDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=1.7 * cm,
        rightMargin=1.7 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.6 * cm,
        title="Crop Yield Project Explanation and Viva Guide",
        author="AG-One",
    )
    doc.build(
        story,
        onFirstPage=lambda c, d: header_footer(c, d, "Explanation & Viva Guide"),
        onLaterPages=lambda c, d: header_footer(c, d, "Explanation & Viva Guide"),
    )
    print("Wrote", OUT, "pages~", doc.page)


if __name__ == "__main__":
    build()
