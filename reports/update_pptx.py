"""Create project-root PPT from college template; update text only (keep logos/layout)."""

from pathlib import Path

from pptx import Presentation

src = Path(r"C:\Users\vasud\Downloads\project.pptx")
dst = Path(r"V:\project\AG-One\AG_One_Crop_Yield_Presentation.pptx")
prs = Presentation(str(src))


def set_shape_text(shape, lines):
    if not shape.has_text_frame:
        return
    tf = shape.text_frame
    font_name, font_size, bold = None, None, None
    for para in tf.paragraphs:
        for run in para.runs:
            if run.font.name:
                font_name = run.font.name
            if run.font.size:
                font_size = run.font.size
            if run.font.bold is not None:
                bold = run.font.bold
            if font_name or font_size:
                break
        if font_name or font_size:
            break

    # Single assignment rebuilds paragraphs without leftover blanks
    tf.text = "\n".join(lines)
    for para in tf.paragraphs:
        for run in para.runs:
            if font_name:
                run.font.name = font_name
            if font_size:
                run.font.size = font_size
            if bold is not None:
                run.font.bold = bold


def update_if(slide, predicate, lines):
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        if predicate(sh.text_frame.text):
            set_shape_text(sh, lines)
            return True
    return False


# Slide 2 title
update_if(
    prs.slides[1],
    lambda t: "Hybrid Deep Learning" in t,
    ["Hybrid Crop Yield Prediction Using MLP, TabNet and CatBoost"],
)

# Contents
update_if(
    prs.slides[2],
    lambda t: "Problem Statement" in t and "Objectives" in t,
    [
        "✔ Problem Statement",
        "✔ Objectives",
        "✔ Limitations",
        "✔ Literature Survey",
        "✔ Research Gap",
        "✔ Existing System",
        "✔ Proposed System Architecture",
        "✔ Methodology",
        "✔ Technologies, Tools, and Software Used",
        "✔ Dataset",
        "✔ Results (Verified)",
        "✔ References",
    ],
)

# Problem
update_if(
    prs.slides[3],
    lambda t: "Crop yield prediction is influenced" in t or "FT-Transformer" in t,
    [
        "Crop yield depends on crop type, location, season, weather, soil, and fertiliser inputs.",
        "These factors interact in complex, nonlinear ways that are hard to capture with a single model.",
        "Public datasets differ in geography and time, so incompatible sources cannot be forced into one table.",
        "Using area or production as features would leak the yield target and inflate scores unfairly.",
        "Model accuracy also varies across crops and regions.",
        "This project builds a hybrid stacking system using MLP, TabNet, and CatBoost on structured Indian agri data.",
    ],
)

# Objectives
update_if(
    prs.slides[4],
    lambda t: "Develop a hybrid" in t or "FT-Transformer" in t,
    [
        "Collect and clean Indian agricultural datasets for yield modeling.",
        "Build a leakage-safe modeling table with compatible state/year joins only.",
        "Train baseline ML models: Linear Regression, Decision Tree, and Random Forest.",
        "Train advanced models: MLP, TabNet, and CatBoost.",
        "Build a stacking hybrid with chronological out-of-fold predictions and a Ridge meta-learner.",
        "Evaluate all models fairly using MAE, RMSE, and R² on years ≥ 2016.",
    ],
)

# Limitations
update_if(
    prs.slides[5],
    lambda t: "Performance depends heavily" in t or "structured agricultural data" in t,
    [
        "Weather is state-capital reanalysis, not district farm weather.",
        "Soil features are state-level SHC medians (static), not plot-level.",
        "Fertiliser history is sparse before ~2013 (~37% match).",
        "IMD rainfall, irrigation, and pesticide series were collected but not joinable at district–year grain.",
        "Multi-crop modeling partly reflects crop-scale differences, which can inflate global R².",
        "Neural OOF folds use reduced epochs for compute; rare TabNet outliers are clipped to [0, 100] t/ha.",
        "Models predict yield; they do not recommend fertiliser or establish causality.",
    ],
)

# Literature
update_if(
    prs.slides[6],
    lambda t: "Existing studies show" in t or "FT-Transformer" in t,
    [
        "ML and DL are widely used for crop yield prediction on climate, soil, and crop data.",
        "Tree ensembles such as Random Forest and gradient boosting often perform well on tabular agri data.",
        "Deep models (MLP, attentive tabular nets) can learn nonlinear interactions in structured features.",
        "Many advanced papers rely on remote sensing or dense temporal imagery not always available here.",
        "Literature stresses data quality, preprocessing, leakage control, and fair temporal validation.",
        "Fewer works combine neural nets and boosting with time-aware stacking on Indian district APY.",
        "This project addresses that gap with MLP + TabNet + CatBoost and chronological OOF stacking.",
    ],
)

# Research gap title + body
update_if(prs.slides[7], lambda t: t.strip().startswith("Reasearch"), ["Research Gap"])
update_if(
    prs.slides[7],
    lambda t: "Limited focus on structured" in t or "FT-Transformer" in t,
    [
        "Need for leakage-safe yield models on structured Indian district APY data.",
        "Many studies do not enforce chronological train/test for future-year evaluation.",
        "Incompatible rainfall/irrigation/price datasets are often merged without key checks.",
        "Single models may miss complementary error patterns of nets vs boosters.",
        "Stacking without out-of-fold predictions can overstate ensemble gains.",
        "Limited open pipelines combining MLP, TabNet, and CatBoost for this setting.",
        "Gap: a reproducible hybrid stacking approach with verified metrics and honest limits.",
    ],
)

# Existing system
update_if(
    prs.slides[8],
    lambda t: "Previous studies use ML" in t,
    [
        "Existing systems use classical ML (RF, SVM, boosting) and deep learning for yield prediction.",
        "Inputs commonly include climate, soil, crop type, and sometimes satellite features.",
        "Some works use SHAP/LIME for interpretation of feature influence.",
        "These methods can work well but often assume dense remote-sensing or crop-specific scopes.",
        "Baseline practice in this project mirrors that landscape with LR, DT, and Random Forest first.",
        "Advanced single models (MLP, TabNet, CatBoost) are then compared before hybridization.",
    ],
)

# Proposed system
update_if(
    prs.slides[10],
    lambda t: "Develop a hybrid deep learning model" in t or "FT-Transformer" in t,
    [
        "Build a hybrid stacking model for crop yield (tonnes/hectare).",
        "Use features: state, district, crop, season, year, weather, fertiliser NPK, soil pH/OC/NPK.",
        "Base learners:",
        "MLP – nonlinear dense network for tabular features.",
        "TabNet – attentive feature selection for tabular data.",
        "CatBoost – gradient boosting with native categorical handling.",
        "Combine via chronological OOF predictions + Ridge / weighted / mean ensembles.",
        "Evaluate with MAE, RMSE, and R² on years ≥ 2016 and compare against baselines.",
    ],
)

# Methodology 1
update_if(
    prs.slides[12],
    lambda t: "proposed methodology" in t.lower() or "Step 1: Data Collection" in t,
    [
        "Systematic workflow for hybrid crop-yield prediction on structured data.",
        "Step 1: Data Collection",
        "• MoA APY, NASA POWER weather, RBI fertiliser, SHC soil (plus other raw sources).",
        "Step 2: Data Preprocessing",
        "• Clean MoA APY; drop invalid yields (≤0 or >100 t/ha); no synthetic rows.",
        "Step 3: Compatible Joins & Features",
        "• Join only on matching state/year keys; exclude area & production (leakage).",
    ],
)

# Methodology 2
update_if(
    prs.slides[13],
    lambda t: "Step 4" in t or "FT-Transformer" in t,
    [
        "Step 4: Chronological Split",
        "• Train ≤ 2015; Test ≥ 2016 (same test for all models).",
        "Step 5: Base Model Training",
        "• Train MLP, TabNet, and CatBoost with model-specific preprocessing.",
        "Step 6: OOF Stacking",
        "• Expanding-window OOF predictions; fit Ridge / weighted / mean meta-combiners.",
        "Step 7: Final Prediction",
        "• Production base models + selected ensemble → yield (t/ha).",
        "Step 8: Evaluation",
        "• Compare MAE, RMSE, R²; crop-wise analysis; document limits.",
    ],
)

# Technologies
s = prs.slides[14]
for sh in s.shapes:
    if not sh.has_text_frame:
        continue
    t = sh.text_frame.text
    if t.startswith("Programming Language"):
        set_shape_text(sh, ["Programming Language", "Python"])
    elif t.startswith("Libraries"):
        set_shape_text(sh, ["Libraries", "Pandas", "NumPy", "Scikit-learn", "Matplotlib", "Joblib"])
    elif "DL Frameworks" in t or "TensorFlow" in t:
        set_shape_text(sh, ["ML / DL Stack", "PyTorch", "pytorch-tabnet", "CatBoost"])
    elif t.startswith("Development Tools"):
        set_shape_text(sh, ["Development Tools", "Git", "VS Code / Cursor", "PowerShell"])

# Dataset
update_if(
    prs.slides[15],
    lambda t: "Dataset Source" in t or "desagri" in t.lower(),
    [
        "Dataset Sources",
        "• MoA/DES district APY (1997–2020)",
        "• NASA POWER state-capital weather",
        "• RBI Table 89 fertiliser NPK",
        "• MoA SHC soil medians",
        "Modeling Table",
        "• 318,802 rows after filters",
        "• Train 247,398 (≤2015) · Test 71,404 (≥2016)",
        "• Target: yield_tonnes_ha (t/ha)",
        "Key Features",
        "• Crop, state, district, season, year",
        "• Temperature, humidity, rainfall, wind",
        "• Soil pH/OC/NPK · Fertiliser NPK",
    ],
)

# Results (was References page 17)
update_if(prs.slides[16], lambda t: t.strip() == "References", ["Results (Verified Test Set)"])
update_if(
    prs.slides[16],
    lambda t: t.strip().startswith("[1]"),
    [
        "Chronological test (year ≥ 2016), target: tonnes/hectare",
        "Linear Regression — MAE 2.719 · RMSE 5.830 · R² 0.761",
        "Decision Tree — MAE 1.650 · RMSE 3.887 · R² 0.894",
        "Random Forest — MAE 1.417 · RMSE 3.589 · R² 0.909",
        "MLP — MAE 1.321 · RMSE 3.637 · R² 0.907",
        "TabNet — MAE 1.679 · RMSE 4.139 · R² 0.879",
        "CatBoost — MAE 1.313 · RMSE 3.545 · R² 0.911 (best individual)",
        "Hybrid Weighted — MAE 1.266 · RMSE 3.468 · R² 0.915",
        "Hybrid Ridge — MAE 1.265 · RMSE 3.420 · R² 0.918 (best RMSE/R²)",
    ],
)

# References page 18
update_if(
    prs.slides[17],
    lambda t: t.strip().startswith("[6]") or "Crop Classification" in t,
    [
        "[1] MoA/DES — District-wise Area, Production and Yield statistics.",
        "[2] NASA POWER — Agroclimatology weather parameters.",
        "[3] RBI Handbook — State-wise fertiliser consumption (Table 89).",
        "[4] MoA Soil Health Card summaries (NPK, pH, OC).",
        "[5] Arik & Pfister — TabNet: Attentive Interpretable Tabular Learning.",
        "[6] Prokhorenkova et al. — CatBoost: unbiased boosting with categorical features.",
        "[7] Project artifacts: ml/, mlp/, tabnet/, catboost/, hybrid/ (verified metrics).",
    ],
)

prs.save(str(dst))
print("Saved", dst)
