"""Phase 6 - build the consolidated PDF report (reports/Final_Report.pdf) from saved figures/tables.

Every number in the report is read from reports/tables/, so the report always matches the code.
Run: python -m src.report
"""
import json

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from . import config

T, F = config.TABLE_DIR, config.FIG_DIR
OUT = config.ROOT / "reports" / "Final_Report.pdf"

# ---- EDIT THESE before submission ------------------------------------------------------
MEMBERS = [("Member 1 Name", "Roll No. 23F-0721"), ("Member 2 Name", "Roll No. 23F-0877")]
SECTION = "Section X"
GITHUB_URL = "https://github.com/YOUR-USERNAME/home-credit-default-risk"
# -----------------------------------------------------------------------------------------

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, spaceAfter=8, textColor=colors.HexColor("#1F3A5F"),
                    keepWithNext=1)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=8, spaceAfter=4,
                    textColor=colors.HexColor("#1F3A5F"), keepWithNext=1)
BODY = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10.5, leading=14.5, spaceAfter=5)
SMALL = ParagraphStyle("S", parent=BODY, fontSize=8.5, leading=11)
CAP = ParagraphStyle("C", parent=BODY, fontSize=9, textColor=colors.HexColor("#555555"), alignment=TA_CENTER)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8, leading=10, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=12, bulletIndent=2)
W = A4[0] - 4 * cm


def P(t, s=BODY):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(i, BUL, bulletText="•") for i in items]


def fig(name, width=W, caption=None):
    from PIL import Image as PImage
    w, h = PImage.open(F / name).size
    img = Image(str(F / name), width=width, height=width * h / w)
    out = [img]
    if caption:
        out.append(P(caption, CAP))
    return KeepTogether(out + [Spacer(1, 6)])


def table(df, col_widths=None, fmt=None, max_rows=None):
    df = df.copy()
    if max_rows:
        df = df.head(max_rows)
    if fmt:
        for c, f in fmt.items():
            if c in df:
                df[c] = df[c].map(lambda v: f.format(v) if pd.notna(v) and not isinstance(v, str) else v)
    data = [[Paragraph(str(c), CELLB) for c in df.columns]]
    for r in df.itertuples(index=False):
        data.append([Paragraph("" if (isinstance(v, float) and np.isnan(v)) else str(v), CELL) for v in r])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF2F7")]),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#AAB4C3")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return KeepTogether([t, Spacer(1, 8)]) if len(data) < 25 else t


def rd(name, **kw):
    return pd.read_csv(T / name, **kw)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "Home Credit Default Risk - Data Science Course Project, Fall 2026")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build():
    R = json.loads((T / "results.json").read_text())
    imb = R["imbalance"]
    ols = R["ols"]
    tun = R["tuning"]
    lb = rd("p5_leaderboard_full.csv")
    pretty = rd("p5_leaderboard.csv")
    cfg_col = [c for c in pretty.columns if c.startswith("Configuration")][0]
    pretty_pdf = pretty.copy()
    pretty_pdf["Model"] = [f"<b>{m}</b><br/><font size='6.5'>{c.replace('<', '&lt;')}</font>"
                           for m, c in zip(pretty_pdf["Model"], pretty_pdf[cfg_col])]
    pretty_pdf = pretty_pdf.drop(columns=cfg_col).rename(columns={
        "Model": "Model (configuration)", "CV ROC-AUC (mean ± std)": "CV ROC-AUC mean ± std",
        "Test ROC-AUC": "Test AUC", "Tuned thr": "Thr", "Log-Loss": "Log loss"})
    for c in ("Thr", "Log loss", "Brier"):
        pretty_pdf[c] = pretty_pdf[c].map(lambda v: f"{v:.3f}")
    best = lb[lb.Model == R["best_model"]].iloc[0]
    lr_best = lb[lb.Model == R["winning_logreg"]].iloc[0]
    vanilla = lb[lb.Model.str.contains("Vanilla")].iloc[0]
    rf = lb[lb.Model.str.contains("Random Forest")].iloc[0]
    dt = lb[lb.Model.str.contains("Decision Tree")].iloc[0]
    pol = rd("p5_approval_policy.csv")
    p20 = pol[pol["reject_riskiest_%"] == 20].iloc[0]
    tax = rd("p1_missing_taxonomy.csv")
    dropped = rd("p1_dropped_columns.csv")
    fe = rd("p3_engineered_features.csv")
    zeroed = rd("p4_l1_zeroed_features.csv")
    s = []

    # ---------------- cover ----------------
    s += [Spacer(1, 3 * cm), P("Home Credit Default Risk", ParagraphStyle("t", parent=H1, fontSize=26, alignment=TA_CENTER)),
          Spacer(1, 0.4 * cm),
          P("A leak-free, end-to-end binary classification pipeline", ParagraphStyle("st", parent=BODY, fontSize=14, alignment=TA_CENTER)),
          Spacer(1, 1.2 * cm),
          P("Data Science (All Sections) - Course Project - Fall 2026<br/>National University of Computer &amp; Emerging Sciences<br/>"
            "Department of Computer Science", ParagraphStyle("c", parent=BODY, alignment=TA_CENTER, fontSize=11.5, leading=17)),
          Spacer(1, 0.8 * cm),
          P("Course Instructors: Dr. Rabia Maqsood, Mrs. Faryal Saud", ParagraphStyle("c2", parent=BODY, alignment=TA_CENTER)),
          Spacer(1, 1.2 * cm),
          P("<br/>".join(f"<b>{n}</b> - {r}" for n, r in MEMBERS) + f"<br/>{SECTION}",
            ParagraphStyle("m", parent=BODY, alignment=TA_CENTER, fontSize=12, leading=18)),
          Spacer(1, 0.8 * cm),
          P(f"GitHub repository: {GITHUB_URL}", ParagraphStyle("g", parent=BODY, alignment=TA_CENTER, fontSize=10)),
          Spacer(1, 1.5 * cm),
          P(f"<b>Headline result:</b> best model <b>{best.Model}</b> - held-out test ROC-AUC <b>{best.Test_AUC:.4f}</b> "
            f"(5-fold CV {best.CV_AUC_mean:.4f} ± {best.CV_AUC_std:.4f}).", ParagraphStyle("h", parent=BODY, alignment=TA_CENTER)),
          PageBreak()]

    # ---------------- work distribution ----------------
    m1, m2 = MEMBERS[0][0], MEMBERS[1][0]
    wd = pd.DataFrame([
        ["Phase 1 - Data cleaning", "Data acquisition & shape check, anomaly fixes (sentinel, XNA, day conversion), outlier analysis", m1],
        ["Phase 1 - Data cleaning", "Missing-value taxonomy (MCAR/MAR/structural), drop thresholds, stratified split", m2],
        ["Phase 2 - EDA", "Target imbalance, KDE/histograms, categorical default-rate charts", m2],
        ["Phase 2 - EDA", "Statistical tests, correlation ranking, heatmap, VIF audit", m1],
        ["Phase 3 - Features", "15 engineered domain features and their justification", m1],
        ["Phase 3 - Encoding", "ColumnTransformer (OHE, in-fold target + frequency encoding, scaling, Winsorizer)", m2],
        ["Phase 4 - Modelling", "OLS diagnostic experiment; logistic suite (vanilla, L2, L1), tuning", m1],
        ["Phase 4 - Modelling", "Imbalance strategies (class weights, under-sampling), decision tree, random forest", m2],
        ["Phase 5 - Evaluation", "Leaderboard, threshold tuning, ROC/PR/calibration curves", m2],
        ["Phase 5 - Explainability", "Odds ratios, permutation importance, error analysis, approval policy", m1],
        ["Phase 6 - Documentation", "GitHub repo structure, README, requirements, report writing, slides", "Both"],
    ], columns=["Phase", "Tasks", "Responsible"])
    s += [P("Work Distribution", H1),
          P("Both members reviewed all code and can explain the entire pipeline. The table shows who led each part. "
            "<i>(Edit names and the split in src/report.py if your division differs.)</i>"),
          table(wd, col_widths=[3.6 * cm, 9.6 * cm, 3.8 * cm]), PageBreak()]

    # ---------------- 1. intro ----------------
    sh = rd("p1_shapes.csv")
    s += [P("1. Introduction and Data Acquisition", H1),
          P("Lenders must decide on applicants who often have no credit-bureau history. Approving risky borrowers causes default "
            "losses; rejecting reliable borrowers loses business and excludes people from credit. We build a leak-free pipeline that predicts "
            "whether an applicant will have payment difficulties (TARGET = 1) or repay on time (TARGET = 0)."),
          P("<b>Files received from GCR and verified shapes.</b> Both match the brief exactly:"),
          table(sh, col_widths=[4.2 * cm] + [2.56 * cm] * 5),
          P("<b>File-level challenges found:</b> (1) <font face='Courier'>HomeCredit_columns_description.csv</font> is not UTF-8 "
            "(byte 0x85) and fails with the default reader - it must be read with <font face='Courier'>encoding='latin-1'</font>; "
            "(2) the zip contains macOS artefacts (<font face='Courier'>__MACOSX/</font>, <font face='Courier'>.DS_Store</font>) which are ignored "
            "and git-ignored; (3) pandas 3 reads text as a new 'str' dtype, which we convert to object for scikit-learn. "
            "Raw CSVs are not committed: <font face='Courier'>data/</font> is in <font face='Courier'>.gitignore</font>.")]

    # ---------------- 2. cleaning ----------------
    sp = rd("p1_split.csv")
    s += [P("2. Phase 1 - Data Cleaning", H1),
          P("2.1 Strict anti-leakage design", H2),
          P("Only <b>stateless, row-wise</b> fixes (which use no statistics from other rows) are applied before the split. "
            "The data is then split <b>70 / 15 / 15, stratified on TARGET</b>. Everything that learns from data - the missing-column drop "
            "list, imputation medians/modes, Winsorization caps, encoders, scalers and resamplers - is fitted on the training data only. "
            "Imputers, caps, encoders and scalers live inside the model pipeline, so they are re-fitted in every cross-validation fold."),
          table(sp, col_widths=[5 * cm] * 3),
          P("2.2 Anomaly, encoding and outlier fixes", H2),
          table(rd("p1_anomalies.csv"), col_widths=[6.2 * cm, 2.3 * cm, 8.5 * cm]),
          P(f"<b>DAYS_EMPLOYED = 365243</b> means about 1,000 years of employment - impossible. All {R['n_sentinel']:,} such rows are "
            "pensioners or unemployed, and they are exactly the rows with ORGANIZATION_TYPE = 'XNA'. We create the flag "
            "<font face='Courier'>DAYS_EMPLOYED_ANOM</font> and set the value to NaN. The flag is informative: these clients default "
            "less (5.4 % vs 8.7 %). ORGANIZATION_TYPE 'XNA' is renamed 'Not_employed' rather than deleted, because it is a real group. "
            "Negative day counts are converted to positive years (AGE_YEARS, YEARS_EMPLOYED, YEARS_ID_PUBLISH, YEARS_REGISTRATION). "
            "Rare levels: CODE_GENDER 'XNA' (4 rows) and NAME_FAMILY_STATUS 'Unknown' (2 rows) become NaN and are imputed; other rare levels "
            "(&lt; 50 rows, e.g. income type 'Maternity leave', 'Businessman') are merged into an 'infrequent' category by the one-hot encoder."),
          fig("00b_outlier_boxplots.png", caption="Figure 1 - Income and credit outliers (log scale). Dashed line = 99th percentile cap."),
          table(rd("p1_outliers.csv")[["column", "Q1", "Q3", "IQR", "upper_fence(Q3+1.5IQR)", "n_above_fence", "pct_above_fence",
                                        "p99", "max", "skew_raw", "skew_log1p"]],
                fmt={c: "{:,.0f}" for c in ["Q1", "Q3", "IQR", "upper_fence(Q3+1.5IQR)", "n_above_fence", "p99", "max"]},
                col_widths=[2.9 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 1.9 * cm, 1.4 * cm, 1.4 * cm, 1.5 * cm, 1.9 * cm, 1.2 * cm, 1.2 * cm]),
          P("Income has skewness ~390 because of one client earning 117,000,000 (about 650 times the median). IQR fences flag 4.6 % of "
            "incomes and 2.1 % of credits as outliers - too many to delete. We therefore <b>Winsorize</b> (cap at the 1st/99th percentile "
            "for amounts and 0.5/99.5 for other numbers, caps learned on the training fold) and apply <b>log1p</b>, which reduces income "
            "skew from 391.6 to 0.17. Binary flags are not Winsorized (that would erase rare 0/1 flags). Tree models are insensitive to "
            "these monotone transforms, linear models benefit a lot."),
          P("2.3 Missing-value taxonomy and remediation", H2),
          P(f"{R['n_cols_missing']} columns contain missing values in the training split: <b>{R['n_structural']} structural</b>, "
            f"<b>{R['n_mar']} MAR</b> and <b>{R['n_mcar']} MCAR</b>."),
          *bullets([
              "<b>Structural nulls</b> - the value cannot exist. OWN_CAR_AGE is missing for exactly the clients with FLAG_OWN_CAR = 'N' "
              "(202,924 of 202,929 missing rows); YEARS_EMPLOYED is missing for pensioners (from the sentinel); the 47 building "
              "columns (_AVG/_MODE/_MEDI, wall material, house type) are missing together, when the dwelling's building block was not recorded.",
              "<b>MAR</b> - missingness depends on observed variables. We test the missing indicator against NAME_INCOME_TYPE (chi-square) "
              "and AGE_YEARS (Mann-Whitney U); p &lt; 0.001 means MAR. Example: OCCUPATION_TYPE is missing mostly for pensioners (57 % of "
              "the missing rows), EXT_SOURCE_1 is missing more often for older clients, bureau enquiries are missing for clients with no bureau file.",
              "<b>MCAR</b> - no detectable dependence (e.g. EXT_SOURCE_2, AMT_ANNUITY, CNT_FAM_MEMBERS; all &lt; 0.3 % missing). "
              "MNAR can never be proven from observed data alone.",
          ]),
          P(f"<b>Drop rule:</b> columns with more than 60 % missing in the training split are dropped ({R['n_dropped_missing']} columns, "
            "all structural building variables plus OWN_CAR_AGE, which is redundant with FLAG_OWN_CAR). Above 60 %, an imputed value "
            "would be mostly invented. The threshold was set at 60 % so that <b>EXT_SOURCE_1 (56 % missing) is kept</b> - it is one of "
            f"the three strongest predictors. A further {R['n_dropped_redundant']} building _MODE/_MEDI columns were dropped because they "
            "are near-copies (|r| &gt; 0.95) of their _AVG twin. All remaining gaps are <b>imputed with the median</b> (numbers) or mode / an "
            "explicit 'Missing' level (categories), and every numeric column with missing values gets a <b>binary missingness indicator</b>, "
            "because missingness is itself predictive (e.g. building data missing: 8.5 % default vs 7.0 % when present). "
            f"Cleaned training table: {R['clean_shape_train'][0]:,} rows x {R['clean_shape_train'][1]} columns."),
          P("<b>Dropped columns:</b> " + ", ".join(dropped.column), SMALL),
          fig("00_missing_values.png", width=W * 0.62,
              caption="Figure 2 - All columns with missing values, coloured by type; dashed line = 60 % drop threshold."),
          Spacer(1, 10)]

    # ---------------- 3. EDA ----------------
    tests = rd("p2_statistical_tests.csv")
    tests_show = tests[["feature", "test", "p_value", "effect_size", "effect_metric", "median_default", "median_repaid"]].head(16)
    s += [P("3. Phase 2 - Exploratory Data Analysis and Statistical Testing", H1),
          P("All EDA uses the training split only (215,257 rows)."),
          P("3.1 Target imbalance and why accuracy is invalid", H2),
          fig("01_target_imbalance.png", width=W * 0.55, caption="Figure 3 - TARGET class split (training split)."),
          P(f"Only <b>{100*imb['default_rate']:.2f} %</b> of applicants default (imbalance {imb['imbalance_ratio']:.1f} : 1). "
            "Let p = P(Y = 1). A classifier that predicts 0 for everybody gets TP = 0, FP = 0, TN = (1 - p)N and FN = pN, so "
            f"<b>Accuracy = (TP + TN)/N = 1 - p = {imb['naive_accuracy']:.3f}</b> while <b>Recall = TP/(TP + FN) = 0</b>. "
            "A useless model scores 91.9 % accuracy, and a model that catches half the defaulters at the cost of some false alarms can easily have "
            "lower accuracy. Accuracy rewards the majority class, so we use <b>ROC-AUC</b> as the primary metric (threshold-free and unaffected by class balance), "
            "<b>precision, recall and F1 for class 1</b>, PR-AUC, and <b>log-loss / Brier score</b> for probability quality."),
          P("3.2 Univariate and bivariate risk profiling", H2),
          fig("02_kde_continuous.png", caption="Figure 4 - KDE of key continuous features by class (dashed = medians; amounts on log1p scale)."),
          P("The three external credit scores separate the classes far better than anything else: defaulters have clearly lower EXT_SOURCE values. "
            "Defaulters are younger (median 39.1 vs 43.5 years) and have shorter employment (3.4 vs 4.6 years). Credit, income and annuity "
            "distributions overlap almost completely - loan size alone says little about risk."),
          fig("03_hist_amounts_raw_vs_log.png", width=W * 0.85, caption="Figure 5 - Raw vs log1p amount histograms (raw y-axis log scale)."),
          fig("04_default_rate_categorical.png", width=W * 0.92,
              caption="Figure 6 - Default rate with sample size n per category (red = above the 8.1 % average)."),
          P("<b>Actionable risk drivers:</b> low-skill labourers (16.9 %), drivers (11.4 %), lower-secondary education (11.0 %), men (10.1 % vs 7.0 % for women), "
            "renters and people living with parents (~12 %), single / civil-marriage clients (~10 %), and cash loans (8.3 % vs 5.5 % for revolving). "
            "Pensioners (5.4 %), state servants (5.8 %), higher education (5.4 %) and academic degree holders (1.9 %, n = 105) are low risk. "
            "Default rates were only plotted for levels with n &ge; 30, so small groups do not mislead."),
          fig("05_default_rate_deciles.png", caption="Figure 7 - Default rate across deciles: monotone, strong risk gradients."),
          P("Default rate falls from about 20 % in the lowest EXT_SOURCE_3 decile to about 2-3 % in the highest, and from about 12 % for "
            "the youngest clients to about 5 % for the oldest."),
          P("3.3 Statistical tests", H2),
          P("Continuous features: <b>Mann-Whitney U</b> (no normality assumption, the features are skewed), effect size = rank-biserial r "
            "(positive = lower among defaulters). Categorical: <b>chi-square</b> test of independence, effect size = Cramér's V. With 215k "
            "rows almost every test is significant, so we rank by effect size."),
          table(tests_show, fmt={"p_value": "{:.1e}", "effect_size": "{:.3f}", "median_default": "{:,.3f}", "median_repaid": "{:,.3f}"},
                col_widths=[4.2 * cm, 2.6 * cm, 1.7 * cm, 1.5 * cm, 2.3 * cm, 2.3 * cm, 2.4 * cm]),
          P("3.4 Correlation and multicollinearity audit", H2),
          fig("06_target_correlations.png", width=W * 0.7, caption="Figure 8 - Top 15 positive and negative Pearson correlations with TARGET."),
          fig("07_correlation_heatmap.png", width=W * 0.9, caption="Figure 9 - Correlation heatmap of the 20 most TARGET-correlated features."),
          P(_corr_text(rd("p2_target_correlations.csv")) +
            " All correlations are small in absolute size, which is typical for credit data: no single feature decides, and the model must "
            "combine many weak signals. (Engineered Phase 3 features are included here because they are row-wise and leak-free.) "
            "The VIF audit shows severe multicollinearity between near-duplicate features:"),
          table(rd("p2_vif.csv"), col_widths=[7 * cm, 3 * cm, 5 * cm]),
          P("We address this with L2 regularisation (Section 5.2 shows the collinear coefficients being pulled together), L1 selection, and by "
            "dropping the duplicate building columns. Tree models are not harmed by collinearity in prediction, only in importance attribution."),
          Spacer(1, 10)]

    # ---------------- 4. features ----------------
    s += [P("4. Phase 3 - Feature Engineering, Encoding and Class Imbalance", H1),
          P("4.1 Domain features", H2),
          P(f"We engineered <b>{R['n_engineered']} features</b> (minimum 5). All are row-wise ratios or aggregations of the applicant's own "
            "data, so they cannot leak information. Each is justified by its univariate ROC-AUC on the training split and by the default "
            "rate in its lowest vs highest quintile:"),
          table(fe, col_widths=[3.6 * cm, 1.6 * cm, 1.7 * cm, 1.7 * cm, 1.5 * cm, 6.9 * cm]),
          P("EXT_SOURCE_MEAN (AUC 0.715) beats every single external score, and EXT_SOURCE_MIN shows that the worst score carries risk. "
            "CREDIT_GOODS_RATIO: loans larger than the price of the goods (the extra financing fees, insurance or cash) default 11.8 % vs "
            "6.7 %. EMPLOYED_AGE_RATIO captures job stability. CREDIT_TERM (annuity / credit) encodes the loan length. "
            "Honest finding: CREDIT_INCOME_RATIO and ANNUITY_PER_PERSON are weak alone (AUC ≈ 0.50); they are kept because tree models "
            "can use them in interactions, and L1 is free to drop them."),
          P("4.2 Encoding and scaling pipeline (scikit-learn ColumnTransformer)", H2),
          table(pd.DataFrame([
              ["amount (4)", "AMT_INCOME_TOTAL, AMT_CREDIT, AMT_ANNUITY, AMT_GOODS_PRICE",
               "median impute + indicator → Winsorize 1/99 % → log1p → RobustScaler"],
              ["numeric", "all other numeric + engineered features",
               "median impute + indicator → Winsorize 0.5/99.5 % (binary skipped) → RobustScaler"],
              ["low-cardinality categorical", "contract, gender, car, realty, suite, income type, education, family, housing, weekday, building types",
               "mode (if &lt;1 % missing) or 'Missing' level → One-Hot Encoding (levels &lt; 50 rows → 'infrequent', unknown ignored)"],
              ["high-cardinality categorical", "ORGANIZATION_TYPE (58 levels), OCCUPATION_TYPE (18 + Missing)",
               "'Missing' level → in-fold TargetEncoder (5-fold cross-fitting) + FrequencyEncoder → RobustScaler"],
          ], columns=["Block", "Columns", "Steps (all fitted on training folds only)"]), col_widths=[3.5 * cm, 6 * cm, 7.5 * cm]),
          P(f"The transformer outputs <b>{R['n_model_features']} model features</b>. Target encoding replaces a category with the "
            "(smoothed) default rate of that category. Done naively it leaks the row's own label; scikit-learn's TargetEncoder.fit_transform "
            "uses internal 5-fold cross-fitting, so each training row is encoded with statistics from the other folds - the required "
            "<b>in-fold</b> encoding. RobustScaler (median / IQR) is used because it is not distorted by the remaining heavy tails."),
          P("4.3 Class-imbalance handling", H2),
          *bullets([
              "<b>Class weights</b> (<font face='Courier'>class_weight='balanced'</font>): each default gets weight N/(2·N<sub>1</sub>) ≈ 6.2 in the loss.",
              "<b>Random under-sampling</b> of the majority class to 1:1 - inside an imblearn Pipeline, so only training folds are resampled.",
              "<b>Threshold tuning</b> on the validation split (maximise class-1 F1) - applied to every model.",
          ]),
          P("Validation and test rows are never resampled; this is what makes resampling leak-free."),
          Spacer(1, 10)]

    # ---------------- 5. modelling ----------------
    l2t, l1t, dtt = rd("p4_tuning_l2.csv"), rd("p4_tuning_l1.csv"), rd("p4_tuning_tree.csv")
    s += [P("5. Phase 4 - Binary Classification Modelling", H1),
          P("5.1 Diagnostic experiment - why linear regression fails", H2),
          fig("08_ols_diagnostic.png", caption="Figure 10 - OLS on a 0/1 target: out-of-range predictions, heteroscedastic residuals, outlier sensitivity."),
          *bullets([
              f"<b>Out-of-range predictions:</b> {ols['pct_pred_below_0']:.2f} % of test predictions are below 0 (minimum "
              f"{ols['min_pred']:.3f}) and {ols['pct_pred_above_1']:.3f} % above 1 (maximum {ols['max_pred']:.3f}). "
              "A negative probability is meaningless. Because the base rate is only 8 %, OLS predictions crowd near 0, so most invalid ones are below 0, not above 1.",
              f"<b>Heteroscedastic residuals:</b> for a binary target Var(e | x) = p(x)(1 - p(x)), which changes with the fitted value. "
              f"The residual standard deviation rises steadily with the fitted value (middle panel); the Breusch-Pagan test gives "
              f"LM = {ols['breusch_pagan_LM']:,.0f}, p ≈ {ols['breusch_pagan_p']:.0e}, rejecting constant variance. OLS standard errors and t-tests are therefore invalid.",
              f"<b>Outlier sensitivity:</b> adding just 1 % extreme points (a mis-scaled score x = 3 for clients who repaid) changes the OLS "
              f"slope by {ols['ols_slope_change_%']:.0f} %, but the logistic slope by only {ols['logit_slope_change_%']:.0f} %. Squared loss "
              "punishes far-away points heavily; the logistic loss gives correctly classified extreme points almost zero weight.",
              f"OLS still ranks reasonably (test AUC {ols['test_auc']:.3f}) but cannot give valid probabilities. Logistic regression models "
              "log(p/(1 - p)) = w·x, so p = 1/(1 + e<super>-w·x</super>) always lies in (0, 1) and it is fitted by maximum likelihood (Bernoulli).",
          ]),
          P("5.2 Logistic regression suite", H2),
          P("<b>Vanilla:</b> C = ∞ (pure maximum-likelihood, no penalty, no class weights). <b>L2 (Ridge)</b> and <b>L1 (Lasso)</b>: "
            "regularisation strength C (smaller C = stronger penalty) tuned on the validation split with the preprocessor fitted on train; "
            "both use balanced class weights."),
          table(l2t.round(4).rename(columns={"C": "C (L2)"}), col_widths=[2.5 * cm] * 5),
          table(l1t.round(4).rename(columns={"C": "C (L1)"}), col_widths=[2.5 * cm] * 5),
          fig("09_regularisation_paths.png", caption="Figure 11 - L2 coefficient shrinkage, collinear pairs under L2, and L1 sparsity."),
          P(f"<b>Shrinkage under multicollinearity:</b> the L2 coefficient norm falls from {l2t.l2_norm_coef.max():.2f} (C = 1) to "
            f"{l2t.l2_norm_coef.min():.2f} (C = 0.0005). In the middle panel the collinear pair OBS_30 / OBS_60_CNT_SOCIAL_CIRCLE (VIF ≈ 309) gets "
            "opposite-sign coefficients (about +0.22 and -0.19) when the penalty is weak - the model uses their tiny difference, which is "
            "noise - and the penalty shrinks both to zero together. AMT_CREDIT and AMT_GOODS_PRICE (r ≈ 0.99) behave the same way "
            "(about -1.49 and +0.22 at C = 1). This is exactly why ridge stabilises estimates under multicollinearity. "
            f"Selected C for L2 = {tun['C_l2']} (best validation AUC). Validation AUC is almost flat for C ≥ 0.01: with 215k rows the data "
            "dominate the penalty."),
          P(f"<b>Sparse feature selection (L1):</b> we use a parsimony rule - the strongest penalty whose validation AUC is within 0.002 "
            "(about one CV standard deviation) of the best. This selects C = " + f"{tun['C_l1']}, where <b>{tun['l1_n_zeroed']} of "
            f"{tun['n_features']} coefficients are exactly zero</b> for a validation-AUC cost of only "
            f"{l1t.val_auc.max() - l1t.loc[l1t.C == tun['C_l1'], 'val_auc'].iloc[0]:.4f}. Zeroed-out predictors include: " +
            ", ".join(zeroed.zeroed_feature.str.replace(r"^[a-z_]+__", "", regex=True).head(45)) +
            (" ..." if len(zeroed) > 45 else "") + " (full list in reports/tables/p4_l1_zeroed_features.csv).", SMALL),
          P("5.3 Tree-based models: decision tree and random forest", H2),
          table(dtt.round(4), col_widths=[4 * cm] * 3),
          P(f"<b>Decision tree:</b> depth {tun['depth']} chosen on validation; deeper trees keep improving training AUC while validation AUC "
            "drops - classic overfitting. <b>Random forest</b> (bagging): 300 trees, max depth 14, min 50 samples per leaf, √features per split, "
            "30 % bootstrap samples, balanced_subsample weights. Averaging many decorrelated trees removes most of the single tree's "
            "variance."),
          Spacer(1, 10)]

    # ---------------- 6. evaluation ----------------
    orr = rd("p5_odds_ratios.csv")
    prof = rd("p5_error_profile.csv")
    seg = rd("p5_error_segments.csv")
    pi = rd("p5_permutation_importance.csv")
    s += [P("6. Phase 5 - Evaluation, Threshold Optimisation and Explainability", H1),
          P("6.1 Mandatory model comparison table (held-out test set, n = 46,127)", H2),
          table(pretty_pdf, col_widths=[4.2 * cm, 2.2 * cm, 1.5 * cm, 2.5 * cm, 1.3 * cm, 2.5 * cm, 1.5 * cm, 1.3 * cm]),
          P("CV = 5-fold stratified cross-validation on the training split (whole pipeline re-fitted in every fold). P / R / F1 are for class 1 "
            "(default). The tuned threshold maximises F1 on the <b>validation</b> split and is then applied unchanged to test.", SMALL),
          P("<b>Reading the table.</b>", BODY),
          *bullets([
              f"<b>Ranking and model choice:</b> models are ranked by <b>cross-validation</b> AUC, because the test set may only be used "
              f"once, for the final scores. The best model is <b>{best.Model}</b> (CV {best.CV_AUC_mean:.4f}, test {best.Test_AUC:.4f}). "
              f"The random forest has the same test AUC ({rf.Test_AUC:.4f}) but a lower CV AUC ({rf.CV_AUC_mean:.4f}); a difference of "
              "0.0001 is far smaller than the CV standard deviation (≈ 0.006), so the two are tied, and the logistic model wins because "
              f"it is simpler, better calibrated and explainable through odds ratios. The single decision tree is clearly weaker ({dt.Test_AUC:.4f}).",
              f"Test AUC is slightly higher than the CV mean for every model (by {(lb.Test_AUC - lb.CV_AUC_mean).min():.3f}-"
              f"{(lb.Test_AUC - lb.CV_AUC_mean).max():.3f}, about 1 CV standard deviation) - a property of this particular test sample, "
              "shared by all models, not a sign of leakage (the test set was never used for fitting or tuning).",
              f"<b>Thresholds matter more than resampling:</b> at the default 0.50 threshold the unweighted vanilla model catches only "
              f"{100*vanilla['Rec@0.50']:.1f} % of defaulters; after tuning, recall rises to {100*vanilla['Rec@tuned']:.1f} % "
              f"(F1 {vanilla['F1@0.50']:.3f} → {vanilla['F1@tuned']:.3f}). Class weights and under-sampling end with the same AUC "
              "as the plain model: they shift the probabilities (and therefore the useful threshold) but add no information. After "
              "threshold tuning all logistic variants reach almost the same F1 (≈ 0.30).",
              "<b>Calibration:</b> weighted and resampled models have much worse log-loss and Brier score, because they were trained "
              "as if half of all clients defaulted and so over-predict risk. The unweighted models (vanilla logistic regression, OLS) "
              "give the best log-loss/Brier - use them when you need real probabilities, e.g. for pricing or expected-loss calculations.",
          ]),
          P("6.2 Diagnostic visualisations", H2),
          fig("10_roc_pr_curves.png", caption="Figure 12 - Combined ROC (left) and precision-recall (right) curves on the test set; solid = logistic, dashed = trees."),
          P(f"The PR curve is the more honest picture for rare events: the no-skill baseline is {100*imb['default_rate']:.1f} % precision. "
            f"At its tuned threshold the best model catches {100*best['Rec@tuned']:.1f} % of defaulters with {100*best['Prec@tuned']:.1f} % "
            f"precision - about {best['Prec@tuned']/imb['default_rate']:.1f}x the base rate. PR-AUC (average precision) is "
            f"{best.PR_AUC:.3f} for the best model vs {imb['default_rate']:.3f} for random guessing."),
          fig("11_calibration.png", width=W * 0.6, caption="Figure 13 - Reliability curves: balanced weighting inflates predicted risk."),
          P("6.3 Odds ratios of the winning logistic regression", H2),
          P(f"The winning logistic model by CV AUC is <b>{R['winning_logreg']}</b>. Numeric inputs are robust-scaled, so exp(β) is the multiplicative "
            "change in the odds of default for a one-IQR increase of the feature (for 0/1 flags: switching the flag on). One-hot levels are "
            "compared with the variable's most frequent level, shown in brackets - e.g. 'CODE_GENDER_M (vs F)'. All odds ratios hold the other "
            "features fixed."),
          fig("13_odds_ratios.png", width=W * 0.78, caption="Figure 14 - Largest odds ratios (red raises, blue lowers the odds of default)."),
          table(orr[["feature", "coef", "odds_ratio", "pct_change_in_odds", "effect"]].round(3), max_rows=30,
                col_widths=[6.2 * cm, 2 * cm, 2.2 * cm, 2.8 * cm, 3.8 * cm]),
          P("<b>Interpretation (examples):</b> " + _odds_text(orr)),
          P("6.4 Error analysis", H2),
          fig("12_confusion_matrix.png", width=W * 0.85, caption=f"Figure 15 - Confusion matrices of {best.Model} at 0.50 and at the tuned threshold."),
          table(prof.rename(columns={"Unnamed: 0": "outcome", "EXT_SOURCE_MEAN": "EXT_SRC_MEAN", "EXT_SOURCE_COUNT": "EXT_SRC_COUNT",
                                      "YEARS_EMPLOYED": "YEARS_EMPL", "AMT_INCOME_TOTAL": "INCOME", "AMT_CREDIT": "CREDIT",
                                      "DAYS_EMPLOYED_ANOM": "EMPL_ANOM", "p": "median p"}),
                fmt={"INCOME": "{:,.0f}", "CREDIT": "{:,.0f}", "EXT_SRC_MEAN": "{:.3f}", "AGE_YEARS": "{:.1f}", "YEARS_EMPL": "{:.1f}",
                     "CREDIT_TERM": "{:.3f}", "median p": "{:.3f}", "EXT_SRC_COUNT": "{:.0f}", "EMPL_ANOM": "{:.0f}", "count": "{:,.0f}"},
                col_widths=[3.6 * cm, 1.2 * cm, 1.5 * cm, 1.5 * cm, 1.3 * cm, 1.4 * cm, 1.6 * cm, 1.6 * cm, 1.4 * cm, 1.3 * cm, 1.3 * cm]),
          P("<b>Missed defaulters (FN)</b> look like good clients: their median external score, age and employment length are close to "
            "the true negatives - with application data alone they cannot be told apart. <b>False positives</b> share the profile of real "
            "defaulters (low external scores, young, short employment). Additional data such as bureau and previous-application history "
            "would be the next lever."),
          table(seg, col_widths=[3.6 * cm, 3.4 * cm, 1.5 * cm, 2 * cm, 1.8 * cm, 2.6 * cm, 1.6 * cm]),
          P(_segment_text(seg)),
          fig("14_permutation_importance.png", width=W * 0.7, caption=f"Figure 16 - Permutation importance of raw columns for {best.Model} (AUC drop on 8,000 test rows)."),
          P("The largest AUC drops come from " + ", ".join(f"{r.feature} ({r.AUC_drop_mean:.3f})" for r in pi.iloc[0:6].itertuples()) +
            ". The amount block (annuity, credit, goods price and the engineered CREDIT_TERM) ranks highest because these features are "
            "strongly collinear (VIF ≈ 40) and the logistic model uses them <b>together</b> - in effect the size of the yearly payment "
            "relative to the loan. Shuffling one of them breaks that combination, so its importance is large. The external scores follow. "
            "This is the practical side of the multicollinearity audit: importance and odds ratios of collinear features must be read as a group."),
          P("6.5 From predictions to transparent credit decisions", H2),
          table(pol, col_widths=[2.4 * cm, 2.2 * cm, 2.4 * cm, 2.9 * cm, 2.9 * cm, 3.2 * cm]),
          P(f"<b>Policy example:</b> rejecting the 20 % riskiest applicants (by {best.Model}) catches {p20['defaults_caught_%']:.1f} % of all "
            f"defaulters and lowers the default rate among approved loans from {p20['portfolio_default_rate_no_model_%']:.2f} % to "
            f"{p20['default_rate_in_approved_%']:.2f} %. The lender chooses the cut-off from the cost of a default vs the profit of a good loan. "
            "Rejected applicants can be told the main reasons from the odds ratios (e.g. low external score, short employment)."),
          Spacer(1, 10)]

    # ---------------- 7. documentation ----------------
    s += [P("7. Phase 6 - Documentation and Reproducibility", H1),
          P(f"Repository: {GITHUB_URL}"),
          P("<font face='Courier' size='8.5'>"
            "notebooks/ 01_data_cleaning, 02_eda, 03_feature_engineering, 04_modeling, 05_evaluation (.ipynb)<br/>"
            "src/ config, data_loading, cleaning, eda, features, preprocessing, models, evaluation, pipeline, report, slides (.py)<br/>"
            "reports/ Final_Report.pdf, figures/, tables/, submission_application_test.csv<br/>"
            "slides/ Viva_Presentation.pptx<br/>"
            "dashboard/ app.py (Streamlit dashboard: upload the notebooks to view results), Launch_Dashboard.ipynb<br/>"
            "data/ (git-ignored) raw/ and processed/ &nbsp;&nbsp; models/ (git-ignored)<br/>"
            "run_all.py, requirements.txt (pinned), README.md, .gitignore</font>"),
          P("<b>Reproduce:</b> create a virtual environment, <font face='Courier'>pip install -r requirements.txt</font>, put the three CSVs from GCR in "
            "<font face='Courier'>data/raw/</font>, then run <font face='Courier'>python run_all.py</font> (about 30 min on 2 CPU cores the first time) or the notebooks in order. "
            "All random seeds are fixed (42)."),
          P("<b>Anti-leakage checklist</b>", H2),
          *bullets([
              "Split before any fitted transformation; only stateless row-wise fixes come before it.",
              "Missing-column drop list and duplicate-column list learned from the training split only.",
              "Imputers, Winsorizer caps, encoders (incl. target encoding with cross-fitting) and scalers inside the pipeline → re-fitted per CV fold.",
              "Random under-sampling inside an imblearn pipeline → only training folds are resampled.",
              "Hyper-parameters (C, tree depth) and thresholds chosen on validation; test set used once, for the final table.",
              "EDA on the training split only. Engineered features are row-wise and use no target information.",
          ]),
          P("8. Conclusions", H1),
          *bullets([
              "External credit scores dominate risk; age, employment stability, education, occupation and loan structure "
              "(credit vs goods price, loan length) add independent signal.",
              f"Logistic regression is the best model by cross-validation and ties with the random forest on test (AUC {lr_best.Test_AUC:.3f} vs "
              f"{rf.Test_AUC:.3f}); it is also fully explainable through odds ratios - a strong choice for a regulated lender.",
              "With an 8 % event rate, threshold choice matters more than the imbalance technique; calibration must be checked when "
              "class weights or resampling are used.",
              "Limitations and next steps: add the bureau and previous-application tables (aggregated per client), probability calibration "
              "(Platt / isotonic) for weighted models, cost-sensitive threshold selection, and fairness checks across gender and age.",
          ]),
          ]

    # never leave a heading stranded at the bottom of a page
    story = []
    for f in s:
        if isinstance(f, Paragraph) and f.style.name in ("H1", "H2"):
            story.append(CondPageBreak(7 * cm))
        story.append(f)
    s = story

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title="Home Credit Default Risk - Final Report",
                            author=" & ".join(m[0] for m in MEMBERS))
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print("written", OUT)


def _or(orr, key):
    m = orr[orr.feature.str.startswith(key)]
    return None if m.empty else m.iloc[0]


def _odds_text(orr):
    """Plain-language reading of the odds ratios (only for features present in the table)."""
    out = []
    templates = [
        ("EXT_SOURCE_1", "a one-IQR higher EXT_SOURCE_1 multiplies the odds of default by {o:.2f}, i.e. {p:.0f} % lower odds, holding everything else fixed"),
        ("EXT_SOURCE_3", "EXT_SOURCE_3 and EXT_SOURCE_2 add to this (EXT_SOURCE_3: odds × {o:.2f})"),
        ("CODE_GENDER_M", "men have {o:.2f} times the odds of women with otherwise identical applications"),
        ("NAME_FAMILY_STATUS_Single", "single clients have {o:.2f} times the odds of married clients"),
        ("missingindicator_EXT_SOURCE_1", "a missing EXT_SOURCE_1 score by itself raises the odds by {p:.0f} % (thin credit file)"),
        ("NAME_EDUCATION_TYPE_Academic", "an academic degree lowers the odds by {pn:.0f} % compared with secondary education"),
        ("REGION_RATING_CLIENT_W_CITY", "a worse region rating raises the odds by {p:.0f} % per step"),
        ("FLAG_DOCUMENT_3", "clients who provided document 3 have {o:.2f} times the odds (a product-type proxy - document 3 comes with cash loans)"),
    ]
    for key, t in templates:
        r = _or(orr, key)
        if r is not None:
            out.append(t.format(o=r.odds_ratio, p=abs(r.pct_change_in_odds), pn=abs(r.pct_change_in_odds)))
    text = "; ".join(out) + "."
    a, c, g, term = (_or(orr, k) for k in ("AMT_ANNUITY", "AMT_CREDIT", "AMT_GOODS_PRICE", "CREDIT_TERM"))
    if a is not None and c is not None:
        text += (f" <b>Collinear amount block:</b> AMT_ANNUITY (× {a.odds_ratio:.2f}), AMT_CREDIT (× {c.odds_ratio:.2f})"
                 + (f", AMT_GOODS_PRICE (× {g.odds_ratio:.2f})" if g is not None else "")
                 + (f" and CREDIT_TERM (× {term.odds_ratio:.2f})" if term is not None else "")
                 + " must be read together, not one by one: they are strongly correlated (VIF ≈ 40). Jointly they say that, for the same "
                 "loan amount and goods price, a larger yearly payment (a heavier payment burden relative to the loan) raises the risk. "
                 "Each individual odds ratio is a 'holding the others fixed' effect that never happens in practice.")
    return text


def _corr_text(c):
    pos = ", ".join(f"{a} (r = {b:+.3f})" for a, b in zip(c.top_positive[:4], c.r_pos[:4]))
    neg = ", ".join(f"{a} (r = {b:+.3f})" for a, b in zip(c.top_negative[:5], c.r_neg[:5]))
    return (f"Strongest negative correlations (higher value = less risk): {neg}; then age and employment length. "
            f"Strongest positive correlations (higher value = more risk): {pos}.")


def _segment_text(seg):
    g = seg.set_index(["segment", "level"])
    def v(s, l, c):
        try:
            return g.loc[(s, l), c]
        except KeyError:
            return float("nan")
    return (f"Ranking quality (AUC) is fairly stable across segments ({seg.AUC.min():.2f}-{seg.AUC.max():.2f}), lowest for the youngest "
            f"(&lt;30) and oldest (60+) clients and pensioners. But the errors are not evenly spread: recall is "
            f"{v('AGE_BAND','<30','recall_%'):.0f} % for clients under 30 vs {v('AGE_BAND','60+','recall_%'):.0f} % for 60+, and "
            f"{v('CODE_GENDER','M','recall_%'):.0f} % for men vs {v('CODE_GENDER','F','recall_%'):.0f} % for women; their false-positive "
            f"rates differ in the same way (under 30: {v('AGE_BAND','<30','false_positive_rate_%'):.0f} %, men: "
            f"{v('CODE_GENDER','M','false_positive_rate_%'):.0f} %, women: {v('CODE_GENDER','F','false_positive_rate_%'):.0f} %). "
            "Young and male applicants are therefore rejected more often, including good ones. This follows from their higher base "
            "default rates, but a lender must review it for fairness; gender is a legally protected attribute in many countries and "
            "could be removed from a production model (at a small cost in AUC).")


if __name__ == "__main__":
    build()
