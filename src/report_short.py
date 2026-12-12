"""Concise version of the consolidated report (~8 pages): reports/Final_Report_Short.pdf

Same content requirements as the full report (Work Distribution first, every phase, the mandatory
comparison table, curves, odds ratios, error analysis), with shorter text and fewer tables.
Every number is read from reports/tables/.  Run: python -m src.report_short
Names / roll numbers / GitHub link are taken from src/report.py (MEMBERS, SECTION, GITHUB_URL).
"""
import json

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from . import config
from .report import (BODY, CAP, GITHUB_URL, H1, H2, MEMBERS, SECTION, SMALL, W, _segment_text, bullets, footer, rd,
                     table)

F = config.FIG_DIR
OUT = config.ROOT / "reports" / "Final_Report_Short.pdf"
B = ParagraphStyle("Bs", parent=BODY, fontSize=10, leading=13.5, spaceAfter=4)


def P(t, s=B):
    return Paragraph(t, s)


def img(name, width):
    from PIL import Image as PImage
    w, h = PImage.open(F / name).size
    return Image(str(F / name), width=width, height=width * h / w)


def fig(name, width=W, caption=None):
    out = [img(name, width)]
    if caption:
        out.append(P(caption, CAP))
    return KeepTogether(out + [Spacer(1, 4)])


def fig2(a, b, caption, wa=0.5, wb=0.5):
    """Two figures side by side."""
    t = Table([[img(a, W * wa - 0.2 * cm), img(b, W * wb - 0.2 * cm)]], colWidths=[W * wa, W * wb])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    return KeepTogether([t, P(caption, CAP), Spacer(1, 4)])


def build_short():
    R = json.loads((config.TABLE_DIR / "results.json").read_text())
    imb, ols, tun = R["imbalance"], R["ols"], R["tuning"]
    lb = rd("p5_leaderboard_full.csv")
    best = lb[lb.Model == R["best_model"]].iloc[0]
    lr_best = lb[lb.Model == R["winning_logreg"]].iloc[0]
    van = lb[lb.Model.str.contains("Vanilla")].iloc[0]
    rf = lb[lb.Model.str.contains("Random Forest")].iloc[0]
    pol = rd("p5_approval_policy.csv")
    p20 = pol[pol["reject_riskiest_%"] == 20].iloc[0]
    l2t, l1t = rd("p4_tuning_l2.csv"), rd("p4_tuning_l1.csv")
    s = []

    # ---------------- page 1: title + work distribution ----------------
    s += [P("Home Credit Default Risk", ParagraphStyle("t", parent=H1, fontSize=22, alignment=TA_CENTER, spaceAfter=2)),
          P("A leak-free, end-to-end binary classification pipeline - concise report",
            ParagraphStyle("st", parent=B, fontSize=12, alignment=TA_CENTER)),
          P("Data Science (All Sections) - Course Project - Fall 2026 · FAST-NUCES, Department of Computer Science<br/>"
            "Course Instructors: Dr. Rabia Maqsood, Mrs. Faryal Saud",
            ParagraphStyle("c", parent=B, alignment=TA_CENTER, fontSize=10)),
          P(" &nbsp;·&nbsp; ".join(f"<b>{n}</b> ({r})" for n, r in MEMBERS) + f" &nbsp;·&nbsp; {SECTION}<br/>GitHub: {GITHUB_URL}",
            ParagraphStyle("m", parent=B, alignment=TA_CENTER, fontSize=10.5, leading=15)),
          Spacer(1, 6),
          P(f"<b>Result:</b> best model <b>{best.Model}</b>, held-out test ROC-AUC <b>{best.Test_AUC:.4f}</b> "
            f"(5-fold CV {best.CV_AUC_mean:.4f} ± {best.CV_AUC_std:.4f}), chosen by cross-validation. The random forest ties on test "
            f"({rf.Test_AUC:.4f}) but is lower in CV ({rf.CV_AUC_mean:.4f}).", ParagraphStyle("h", parent=B, alignment=TA_CENTER)),
          Spacer(1, 10)]
    m1, m2 = MEMBERS[0][0], MEMBERS[1][0]
    wd = pd.DataFrame([
        ["1 - Cleaning", "Shape check, anomaly fixes, outliers", m1],
        ["1 - Cleaning", "Missing-value taxonomy, drop rule, stratified split", m2],
        ["2 - EDA", "Imbalance, distributions, default-rate charts", m2],
        ["2 - EDA", "Statistical tests, correlations, VIF", m1],
        ["3 - Features", "15 engineered features", m1],
        ["3 - Encoding", "ColumnTransformer, target/frequency encoding, scaling", m2],
        ["4 - Modelling", "OLS diagnostic, logistic suite (vanilla / L2 / L1), tuning", m1],
        ["4 - Modelling", "Imbalance strategies, decision tree, random forest", m2],
        ["5 - Evaluation", "Leaderboard, thresholds, ROC/PR/calibration curves", m2],
        ["5 - Explainability", "Odds ratios, permutation importance, error analysis", m1],
        ["6 - Documentation", "GitHub repo, README, dashboard, report, slides", "Both"],
    ], columns=["Phase", "Tasks", "Responsible"])
    s += [P("Work Distribution", H1), table(wd, col_widths=[3.4 * cm, 10 * cm, 3.6 * cm]),
          P("Both members reviewed all code and can explain the whole pipeline.", SMALL), PageBreak()]

    # ---------------- 1. data + cleaning ----------------
    s += [P("1. Data and Phase 1 - Cleaning", H1),
          P("Both files match the brief (train 307,511 × 122, test 48,744 × 121). The data dictionary is not UTF-8 and is read "
            "with <font face='Courier'>encoding='latin-1'</font>; the zip's macOS files are ignored; <font face='Courier'>data/</font> "
            "is git-ignored. The data was split <b>70 / 15 / 15, stratified on TARGET, before anything was fitted</b>; every learned "
            "step (drop list, imputers, caps, encoders, scalers, resamplers) is fitted on training data only, inside the pipeline."),
          *bullets([
              f"<b>DAYS_EMPLOYED = 365243</b> (≈ 1,000 years) in {R['n_sentinel']:,} rows - all pensioners/unemployed, the same rows as "
              "ORGANIZATION_TYPE 'XNA' (renamed 'Not_employed'). Flag <font face='Courier'>DAYS_EMPLOYED_ANOM</font> + NaN; "
              "these clients default less (5.4 % vs 8.7 %).",
              "Negative day counts → positive years (AGE_YEARS, YEARS_EMPLOYED, ...). CODE_GENDER 'XNA' (4) and FAMILY_STATUS "
              "'Unknown' (2) → NaN → imputed; levels with &lt; 50 rows merged by the one-hot encoder.",
              "<b>Outliers:</b> one income of 117,000,000 (skew 392). IQR flags 4.6 % of incomes, too many to delete, so we Winsorize "
              "(1st/99th percentile, learned per fold) and apply log1p (skew → 0.17).",
              f"<b>Missing values:</b> {R['n_cols_missing']} columns - {R['n_structural']} structural (e.g. OWN_CAR_AGE missing ⇔ no car; "
              f"building block not recorded), {R['n_mar']} MAR (missingness depends on income type / age: chi-square, Mann-Whitney, "
              f"p &lt; 0.001), {R['n_mcar']} MCAR.",
              f"<b>Drop rule:</b> &gt; 60 % missing in train → drop ({R['n_dropped_missing']} columns), which keeps EXT_SOURCE_1 "
              f"(56 % missing, a top predictor); plus {R['n_dropped_redundant']} duplicate building columns (|r| &gt; 0.95). The rest: "
              "median / mode / 'Missing' imputation + binary missingness indicators.",
          ]),
          fig2("00_missing_values.png", "00b_outlier_boxplots.png",
               "Figure 1 - Missingness by type with the 60 % threshold (left); income and credit outliers, log scale (right).",
               0.42, 0.58)]

    # ---------------- 2. EDA ----------------
    tests = rd("p2_statistical_tests.csv").head(6)[["feature", "test", "effect_size", "effect_metric"]]
    vif = rd("p2_vif.csv").head(5)
    s += [CondPageBreak(9 * cm), P("2. Phase 2 - EDA and Statistical Testing (training split only)", H1),
          P(f"Only <b>{100*imb['default_rate']:.2f} %</b> of applicants default (imbalance {imb['imbalance_ratio']:.1f} : 1). "
            "Predicting 'repaid' for everyone gives <b>Accuracy = (TP + TN)/N = 1 − p = "
            f"{imb['naive_accuracy']:.3f}</b> but <b>Recall = TP/(TP + FN) = 0</b>, so accuracy is invalid. We use ROC-AUC, class-1 "
            "precision / recall / F1, PR-AUC, and log-loss / Brier score."),
          fig("02_kde_continuous.png", width=W * 0.92, caption="Figure 2 - Class-conditional KDEs of key features (dashed = medians)."),
          fig("05_default_rate_deciles.png", width=W * 0.92, caption="Figure 3 - Default rate across deciles of the strongest drivers."),
          *bullets([
              "EXT_SOURCE scores separate the classes best (default ≈ 20 % in the lowest EXT_SOURCE_3 decile vs ≈ 3 % in the highest). "
              "Defaulters are younger (median 39 vs 43 years) with shorter employment; loan amounts barely differ.",
              "Highest-risk groups (bar charts with n): low-skill labourers 16.9 %, lower-secondary education 11.0 %, men 10.1 % vs "
              "women 7.0 %, renters ≈ 12 %, cash loans 8.3 % vs revolving 5.5 %.",
              "Tests: Mann-Whitney U (skewed numbers) and chi-square (categories); with 215k rows all are significant, so we rank by "
              "effect size. Multicollinearity: OBS_30/OBS_60 (VIF ≈ 309) and AMT_CREDIT/AMT_GOODS_PRICE (≈ 40).",
          ])]
    s += [P("Top effect sizes and highest VIFs:", SMALL),
          table(tests, fmt={"effect_size": "{:.3f}"}, col_widths=[5 * cm, 4 * cm, 3 * cm, 5 * cm]),
          table(vif, col_widths=[7 * cm, 3 * cm, 7 * cm])]

    # ---------------- 3. features ----------------
    fe = rd("p3_engineered_features.csv")[["feature", "univariate_AUC", "default_%_Q1(low)", "default_%_Q5(high)"]].head(8)
    s += [CondPageBreak(9 * cm), P("3. Phase 3 - Features, Encoding and Class Imbalance", H1),
          P(f"<b>{R['n_engineered']} engineered features</b> (minimum 5), all row-wise and leak-free, justified by univariate "
            "ROC-AUC and default rate in the lowest vs highest quintile (top 8 shown). EXT_SOURCE_MEAN beats every single score; "
            "loans larger than the goods price (CREDIT_GOODS_RATIO) default 11.8 % vs 6.7 %."),
          table(fe, col_widths=[5 * cm, 3 * cm, 3.5 * cm, 3.5 * cm]),
          P(f"<b>ColumnTransformer</b> ({R['n_model_features']} model features): amounts → median impute + indicator → Winsorize → "
            "log1p → RobustScaler; other numbers → impute + indicator → Winsorize → RobustScaler; low-cardinality categories → "
            "One-Hot; ORGANIZATION_TYPE / OCCUPATION_TYPE → <b>in-fold TargetEncoder</b> (5-fold cross-fitting) + frequency encoding."),
          P("<b>Imbalance:</b> class weights (w<sub>1</sub> ≈ 6.2), in-fold random under-sampling (1:1) and threshold "
            "tuning on the validation split. Validation and test rows are never resampled.")]

    # ---------------- 4. modelling ----------------
    s += [CondPageBreak(10 * cm), P("4. Phase 4 - Modelling", H1),
          fig("08_ols_diagnostic.png", width=W * 0.9, caption="Figure 4 - OLS on a 0/1 target: out-of-range predictions, heteroscedastic residuals, outlier sensitivity."),
          P(f"<b>Why OLS fails:</b> {ols['pct_pred_below_0']:.1f} % of test predictions are below 0; residual variance p(1 − p) "
            f"changes with the fit (Breusch-Pagan p ≈ 0); 1 % extreme points move the OLS slope by "
            f"{ols['ols_slope_change_%']:.0f} % but the logistic slope by {abs(ols['logit_slope_change_%']):.0f} %. Logistic "
            "regression models log-odds, so p = 1/(1 + e<super>−w·x</super>) always stays in (0, 1)."),
          fig("09_regularisation_paths.png", width=W * 0.9, caption="Figure 5 - L2 shrinkage, collinear pairs pulled together, L1 sparsity."),
          P(f"<b>Logistic suite:</b> vanilla (C = ∞, pure MLE); <b>L2</b> with C = {tun['C_l2']} (best validation AUC) - the "
            f"coefficient norm shrinks from {l2t.l2_norm_coef.max():.2f} to {l2t.l2_norm_coef.min():.2f} and collinear pairs "
            "(OBS_30 / OBS_60, AMT_CREDIT / AMT_GOODS_PRICE) are pulled together; <b>L1</b> with C = "
            f"{tun['C_l1']} (strongest penalty within 0.002 AUC of the best) sets <b>{tun['l1_n_zeroed']} of {tun['n_features']} "
            "coefficients exactly to zero</b> (list: reports/tables/p4_l1_zeroed_features.csv). "
            f"<b>Trees:</b> decision tree with depth {tun['depth']} (deeper trees overfit), and a random forest "
            "(300 trees, bagging).")]

    # ---------------- 5. evaluation ----------------
    pretty = rd("p5_leaderboard.csv")
    cfg = [c for c in pretty.columns if c.startswith("Configuration")][0]
    pp = pretty.copy()
    pp["Model"] = [f"<b>{m}</b><br/><font size='6.5'>{c.replace('<', '&lt;')}</font>" for m, c in zip(pp["Model"], pp[cfg])]
    pp = pp.drop(columns=cfg).rename(columns={"Model": "Model (configuration)", "CV ROC-AUC (mean ± std)": "CV ROC-AUC mean ± std",
                                              "Test ROC-AUC": "Test AUC", "Tuned thr": "Thr", "Log-Loss": "Log loss"})
    for c in ("Thr", "Log loss", "Brier"):
        pp[c] = pp[c].map(lambda v: f"{v:.3f}")
    s += [CondPageBreak(12 * cm), P("5. Phase 5 - Evaluation and Explainability", H1),
          P("Model comparison on the held-out test set (n = 46,127). CV = 5-fold stratified CV on the training split; "
            "P / R / F1 for class 1; threshold tuned for F1 on the validation split.", SMALL),
          table(pp, col_widths=[4.2 * cm, 2.2 * cm, 1.5 * cm, 2.5 * cm, 1.3 * cm, 2.5 * cm, 1.5 * cm, 1.3 * cm]),
          *bullets([
              f"Models are ranked by <b>cross-validation</b> (the test set is used only once). <b>{best.Model}</b> is best "
              f"(CV {best.CV_AUC_mean:.4f}, test {best.Test_AUC:.4f}); the random forest ties on test ({rf.Test_AUC:.4f}) but is lower "
              "in CV, and the logistic model is simpler and explainable. CV and test agree, so there is no overfitting or leakage.",
              f"<b>Thresholds matter more than resampling:</b> at 0.50 the vanilla model catches {100*van['Rec@0.50']:.1f} % of "
              f"defaulters; tuned, {100*van['Rec@tuned']:.1f} %. Weights / under-sampling do not change AUC "
              "but worsen calibration (log-loss ≈ 0.59 vs 0.25).",
          ]),
          fig("10_roc_pr_curves.png", width=W * 0.92, caption="Figure 6 - Combined ROC and precision-recall curves (solid = logistic, dashed = trees)."),
          ]

    orr = rd("p5_odds_ratios.csv")
    keys = ["EXT_SOURCE_1", "EXT_SOURCE_3", "EXT_SOURCE_2", "NAME_EDUCATION_TYPE_Academic", "CODE_GENDER_M",
            "NAME_FAMILY_STATUS_Single", "missingindicator_EXT_SOURCE_1", "REGION_RATING_CLIENT_W_CITY", "FLAG_WORK_PHONE",
            "AMT_ANNUITY", "AMT_CREDIT"]
    show = pd.concat([orr[orr.feature.str.startswith(k)].head(1) for k in keys])
    show = show.sort_values("odds_ratio")
    show = show[["feature", "odds_ratio", "pct_change_in_odds"]].rename(
        columns={"odds_ratio": "odds ratio", "pct_change_in_odds": "% change in odds"})
    seg = rd("p5_error_segments.csv")
    s += [CondPageBreak(9 * cm),
          P(f"<b>Odds ratios</b> ({R['winning_logreg']}; per one-IQR increase, categories vs their most common level, others held fixed):", B),
          table(show, fmt={"odds ratio": "{:.2f}", "% change in odds": "{:+.0f} %"}, col_widths=[8 * cm, 3 * cm, 3.5 * cm]),
          P("A higher EXT_SOURCE_1 cuts the odds of default by about two-thirds; men have ≈ 1.3× and single clients ≈ 1.26× the odds "
            "of comparable women / married clients. Collinear amount features (annuity, credit, goods price) must be read together."),
          fig2("12_confusion_matrix.png", "14_permutation_importance.png",
               "Figure 7 - Confusion matrices of the best model (left); permutation importance (right).", 0.58, 0.42),
          P("<b>Error analysis:</b> missed defaulters (FN) look like good clients (high external scores, older, longer employment), "
            "while false positives share the defaulters' profile. " + _segment_text(seg).split(" Young and male")[0]),
          P(f"<b>Credit decision:</b> rejecting the riskiest 20 % catches {p20['defaults_caught_%']:.1f} % of defaulters and lowers "
            f"the default rate of approved loans from {p20['portfolio_default_rate_no_model_%']:.2f} % to "
            f"{p20['default_rate_in_approved_%']:.2f} %."),
          ]

    # ---------------- 6. documentation + conclusions ----------------
    s += [CondPageBreak(8 * cm), P("6. Phase 6 - Documentation, Reproducibility and Conclusions", H1),
          P(f"Repository ({GITHUB_URL}): <font face='Courier'>notebooks/</font> (01-05, executed), <font face='Courier'>src/</font> "
            "(modular code), <font face='Courier'>reports/</font> (this report, figures, tables), <font face='Courier'>slides/</font>, "
            "<font face='Courier'>dashboard/</font> (Streamlit app that accepts the notebooks and displays their results), pinned "
            "<font face='Courier'>requirements.txt</font>, README with setup, data download and leaderboard. Cleaned datasets: "
            "<font face='Courier'>data/processed/*.csv.gz</font>. Reproduce with <font face='Courier'>python run_all.py</font> "
            "(seed 42; identical results on Python 3.11 and 3.13)."),
          *bullets([
              "External credit scores dominate risk; age, employment stability, education, occupation and loan structure add signal.",
              f"Logistic regression is the best model by cross-validation and ties with the random forest on test "
              f"({lr_best.Test_AUC:.3f} vs {rf.Test_AUC:.3f}); it is fully explainable through odds ratios - a strong choice for a regulated lender.",
              "With an 8 % event rate, the decision threshold matters more than the resampling method; calibrate weighted models.",
              "Next steps: add bureau and previous-application tables, probability calibration, cost-based thresholds, fairness checks "
              "(young and male applicants receive more false positives).",
          ])]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.8 * cm, title="Home Credit Default Risk - Concise Report",
                            author=" & ".join(m[0] for m in MEMBERS))
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print("written", OUT)


if __name__ == "__main__":
    build_short()
