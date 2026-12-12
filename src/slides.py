"""Build slides/Viva_Presentation.pptx from saved figures and tables.  Run: python -m src.slides"""
import json

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from . import config

T, F = config.TABLE_DIR, config.FIG_DIR
NAVY = RGBColor(0x1F, 0x3A, 0x5F)


def _title(slide, text):
    tb = slide.shapes.add_textbox(Inches(0.4), Inches(0.2), Inches(12.5), Inches(0.8))
    p = tb.text_frame.paragraphs[0]
    p.text = text
    p.font.size, p.font.bold, p.font.color.rgb = Pt(28), True, NAVY


def _bullets(slide, items, left=0.5, top=1.2, width=12.3, height=5.8, size=18):
    tf = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height)).text_frame
    tf.word_wrap = True
    for i, t in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = "• " + t
        p.font.size = Pt(size)
        p.space_after = Pt(8)


def _img(slide, name, left, top, width=None, height=None):
    kw = {}
    if width:
        kw["width"] = Inches(width)
    if height:
        kw["height"] = Inches(height)
    slide.shapes.add_picture(str(F / name), Inches(left), Inches(top), **kw)


def _table(slide, df, left, top, width, font=11):
    rows, cols = df.shape[0] + 1, df.shape[1]
    tbl = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(0.3 * rows)).table
    for j, c in enumerate(df.columns):
        tbl.cell(0, j).text = str(c)
    for i, r in enumerate(df.itertuples(index=False), start=1):
        for j, v in enumerate(r):
            tbl.cell(i, j).text = str(v)
    for i in range(rows):
        for j in range(cols):
            for p in tbl.cell(i, j).text_frame.paragraphs:
                p.font.size = Pt(font)


def build():
    R = json.loads((T / "results.json").read_text())
    pretty = pd.read_csv(T / "p5_leaderboard.csv")
    pretty = pretty.drop(columns=[c for c in pretty.columns if c.startswith("Configuration")])
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]

    s = prs.slides.add_slide(blank)
    _title(s, "Home Credit Default Risk - Leak-free Classification Pipeline")
    _bullets(s, ["Data Science Course Project - Fall 2026, FAST-NUCES",
                 "Team: Member 1, Member 2 (edit)",
                 f"Best model: {R['best_model']} - test ROC-AUC {R['best_test_auc']:.4f}",
                 "307,511 applications x 122 columns; 8.07 % defaults"], top=2.0, size=22)

    s = prs.slides.add_slide(blank)
    _title(s, "Phase 1 - Cleaning discoveries")
    _bullets(s, [f"Shapes verified; data dictionary is latin-1, zip has macOS junk",
                 f"DAYS_EMPLOYED = 365243 in {R['n_sentinel']:,} rows = pensioners/unemployed → flag + NaN",
                 "CODE_GENDER 'XNA' (4), FAMILY 'Unknown' (2) → NaN; ORG 'XNA' → 'Not_employed'",
                 "Income outlier 117M (skew 392 → 0.17 after log1p); Winsorize 1/99 %",
                 f"Missing: {R['n_structural']} structural, {R['n_mar']} MAR, {R['n_mcar']} MCAR; "
                 f"drop > 60 % ({R['n_dropped_missing']}) + {R['n_dropped_redundant']} duplicates",
                 "Stratified 70/15/15 split BEFORE any fitted step"], width=6.3, size=16)
    _img(s, "00_missing_values.png", 7.0, 1.0, height=6.3)

    s = prs.slides.add_slide(blank)
    _title(s, "Phase 2 - Imbalance and why accuracy fails")
    _img(s, "01_target_imbalance.png", 0.4, 1.2, width=5.5)
    _bullets(s, ["Always predicting 'repaid' → accuracy = 1 - p = 0.919, recall = 0",
                 "Primary metric: ROC-AUC; plus class-1 precision/recall/F1, PR-AUC",
                 "Calibration: log-loss and Brier score"], left=6.2, width=6.8, size=18)

    s = prs.slides.add_slide(blank)
    _title(s, "Phase 2 - Risk drivers")
    _img(s, "02_kde_continuous.png", 0.3, 1.1, width=12.7)

    s = prs.slides.add_slide(blank)
    _title(s, "Phase 2 - Default rate by category (with n)")
    _img(s, "04_default_rate_categorical.png", 3.4, 1.0, height=6.4)

    s = prs.slides.add_slide(blank)
    _title(s, "Phase 2 - Correlation and multicollinearity")
    _img(s, "06_target_correlations.png", 0.3, 1.0, height=6.2)
    _table(s, pd.read_csv(T / "p2_vif.csv").head(8), 7.0, 1.3, 5.8, font=11)

    s = prs.slides.add_slide(blank)
    _title(s, "Phase 3 - Features and leak-free pipeline")
    fe = pd.read_csv(T / "p3_engineered_features.csv")[["feature", "univariate_AUC", "default_%_Q1(low)", "default_%_Q5(high)"]].head(8)
    _table(s, fe, 0.3, 1.2, 7.0, font=11)
    _bullets(s, ["Amounts: impute → Winsorize → log1p → RobustScaler",
                 "Low-card cats: One-Hot (rare → infrequent)",
                 "ORGANIZATION / OCCUPATION: in-fold TargetEncoder + frequency",
                 "Imbalance: class weights, in-fold under-sampling, threshold tuning"],
             left=7.6, width=5.5, size=15)

    s = prs.slides.add_slide(blank)
    _title(s, "Phase 4 - Why OLS fails for a 0/1 target")
    _img(s, "08_ols_diagnostic.png", 0.2, 1.2, width=12.9)
    o = R["ols"]
    _bullets(s, [f"{o['pct_pred_below_0']:.1f} % predictions < 0; Breusch-Pagan p ≈ 0; 1 % outliers move OLS slope "
                 f"{o['ols_slope_change_%']:.0f} % vs logistic {o['logit_slope_change_%']:.0f} %"], top=5.6, size=16)

    s = prs.slides.add_slide(blank)
    _title(s, "Phase 4 - Regularisation: shrinkage and sparsity")
    _img(s, "09_regularisation_paths.png", 0.2, 1.2, width=12.9)
    tn = R["tuning"]
    _bullets(s, [f"L2 C = {tn['C_l2']}; L1 C = {tn['C_l1']} zeroes {tn['l1_n_zeroed']} of {tn['n_features']} coefficients; "
                 f"tree depth = {tn['depth']}"], top=5.6, size=16)

    s = prs.slides.add_slide(blank)
    _title(s, "Phase 5 - Model leaderboard (held-out test)")
    _table(s, pretty, 0.2, 1.1, 12.9, font=10)

    s = prs.slides.add_slide(blank)
    _title(s, "Phase 5 - ROC and precision-recall curves")
    _img(s, "10_roc_pr_curves.png", 0.3, 1.1, width=12.7)

    s = prs.slides.add_slide(blank)
    _title(s, "Phase 5 - Explainability")
    _img(s, "13_odds_ratios.png", 0.2, 1.0, height=6.3)
    _img(s, "14_permutation_importance.png", 6.9, 1.3, width=6.2)

    s = prs.slides.add_slide(blank)
    _title(s, "Phase 5 - Errors and credit decisions")
    _img(s, "12_confusion_matrix.png", 0.2, 1.1, width=6.6)
    pol = pd.read_csv(T / "p5_approval_policy.csv")[["reject_riskiest_%", "defaults_caught_%", "default_rate_in_approved_%"]]
    _table(s, pol, 7.2, 1.3, 5.8, font=12)

    s = prs.slides.add_slide(blank)
    _title(s, "Conclusions")
    _bullets(s, ["External scores dominate; age, employment stability, education, occupation, loan structure add signal",
                 "Logistic regression is the best model by CV, ties with random forest on test, and is fully explainable (odds ratios)",
                 "Threshold choice matters more than the resampling method; weighting hurts calibration",
                 "Next: bureau / previous-application tables, calibration, cost-based thresholds, fairness checks"], size=20)

    out = config.ROOT / "slides" / "Viva_Presentation.pptx"
    prs.save(out)
    print("written", out)


if __name__ == "__main__":
    build()
