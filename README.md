# Home Credit Default Risk — Leak-free Binary Classification Pipeline

Data Science course project (Fall 2026), FAST-NUCES. We predict whether a loan applicant will have payment
difficulties (`TARGET = 1`) or repay on time (`TARGET = 0`) using `application_train.csv`
(307,511 applications × 122 columns), following all six project phases.

**Best model (chosen by cross-validation):** logistic regression — 5-fold CV ROC-AUC **0.7501 ± 0.0065**,
held-out test ROC-AUC **0.7545**, interpreted with odds ratios. The random forest ties on test (0.7546) but is lower in CV
(0.7479).

## Final leaderboard (held-out test set, n = 46,127)

Models are ranked by cross-validation ROC-AUC (the test set is used only once, for the final scores).

| Model                                     | Configuration (algorithm / imbalance / regularization)                              | CV ROC-AUC (mean ± std)   |   Test ROC-AUC | P / R / F1 @0.50      |   Tuned thr | P / R / F1 @tuned     |   Log-Loss |   Brier |
|:------------------------------------------|:------------------------------------------------------------------------------------|:--------------------------|---------------:|:----------------------|------------:|:----------------------|-----------:|--------:|
| LogReg Vanilla (no penalty, no weighting) | C=inf (pure MLE), class_weight=None                                                 | 0.7501 ± 0.0065           |         0.7545 | 0.576 / 0.013 / 0.026 |       0.151 | 0.242 / 0.415 / 0.306 |     0.2472 |  0.068  |
| LogReg L2 Ridge (balanced)                | L2, C=0.25, class_weight=balanced                                                   | 0.7500 ± 0.0064           |         0.7544 | 0.163 / 0.688 / 0.263 |       0.659 | 0.234 / 0.429 / 0.303 |     0.5889 |  0.2016 |
| LogReg L2 + RandomUnderSampler            | L2, C=0.25, in-fold random under-sampling to 1:1                                    | 0.7492 ± 0.0062           |         0.7534 | 0.163 / 0.687 / 0.263 |       0.639 | 0.223 / 0.466 / 0.302 |     0.5906 |  0.2022 |
| LogReg L1 Lasso (balanced)                | L1, C=0.01, saga, class_weight=balanced                                             | 0.7488 ± 0.0063           |         0.7531 | 0.162 / 0.686 / 0.262 |       0.631 | 0.218 / 0.469 / 0.298 |     0.5907 |  0.2022 |
| Random Forest (bagging)                   | 300 trees, max_depth=14, leaf>=50, sqrt features, 30% bootstrap, balanced_subsample | 0.7479 ± 0.0062           |         0.7546 | 0.191 / 0.573 / 0.287 |       0.565 | 0.231 / 0.452 / 0.305 |     0.5086 |  0.1656 |
| OLS Linear Regression (diagnostic)        | OLS on 0/1 target, predictions clipped to [0,1] only for scoring                    | 0.7479 ± 0.0064           |         0.7516 | 0.000 / 0.000 / 0.000 |       0.147 | 0.217 / 0.474 / 0.298 |     0.2672 |  0.069  |
| Decision Tree (depth-constrained)         | max_depth=6, min_samples_leaf=100, class_weight=balanced                            | 0.7228 ± 0.0055           |         0.7318 | 0.165 / 0.635 / 0.262 |       0.666 | 0.216 / 0.411 / 0.283 |     0.6017 |  0.207  |

CV = 5-fold stratified cross-validation on the training split, with the whole pipeline re-fitted in every fold.
P / R / F1 are for class 1 (default). Thresholds are tuned for F1 on the validation split and then applied to test.
The OLS row is the Phase 4 diagnostic (predictions clipped to [0, 1] only for scoring).

## Repository structure

```
├── notebooks/            01_data_cleaning → 02_eda → 03_feature_engineering → 04_modeling → 05_evaluation
├── src/                  modular code used by the notebooks
│   ├── config.py         paths, seeds, thresholds
│   ├── data_loading.py   load CSVs, shape check, latin-1 data dictionary
│   ├── cleaning.py       anomalies, missing taxonomy, outliers, stratified split
│   ├── eda.py            plots, statistical tests, correlation / VIF audit
│   ├── features.py       15 engineered domain features
│   ├── preprocessing.py  ColumnTransformer, Winsorizer, FrequencyEncoder, TargetEncoder
│   ├── models.py         OLS diagnostic, tuning, model zoo, cross-validation
│   ├── evaluation.py     metrics, thresholds, curves, odds ratios, error analysis
│   ├── pipeline.py       phase1 … phase5 orchestration
│   ├── report.py         builds reports/Final_Report.pdf (full report)
│   ├── report_short.py   builds reports/Final_Report_Short.pdf (concise report)
│   └── slides.py         builds slides/Viva_Presentation.pptx
├── reports/              Final_Report_Short.pdf, Final_Report.docx, figures/, tables/
├── slides/               Viva_Presentation.pptx
├── dashboard/            app.py (Streamlit dashboard that reads the notebooks) + Launch_Dashboard.ipynb
├── data/                 (git-ignored) raw/ and processed/
├── models/               (git-ignored) fitted pipelines
├── run_all.py            runs every phase end to end
└── requirements.txt      pinned versions
```

## Setup

Requires **Python 3.11, 3.12 or 3.13** (tested on 3.11 and 3.13). Check with `python --version`.

```bash
# 1. create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate            # Windows (PowerShell): .venv\Scripts\Activate.ps1
                                     # Windows (cmd):        .venv\Scripts\activate.bat
# 2. install the pinned libraries
pip install -r requirements.txt
```

## Dataset download

The raw data is **not** committed (`data/` is in `.gitignore`).

1. Download the Home Credit Default Risk zip from **Google Classroom (GCR)**.
2. Extract it and copy these three files into `data/raw/` (create the folder if needed):
   - `application_train.csv`: expected shape 307,511 × 122
   - `application_test.csv`: expected shape 48,744 × 121
   - `HomeCredit_columns_description.csv`: data dictionary (**latin-1 encoded**, not UTF-8)
3. Ignore the `__MACOSX/` folder and `.DS_Store` files inside the zip.

Phase 1 checks both shapes and prints a WARNING table if they do not match the brief.

## Run

**Option A, everything in one command:**

```bash
python run_all.py              # all 5 phases + PDF report + slides; ~30 min the first time
python -m src.report           # (optional) rebuild only the PDF report from saved tables/figures
python -m src.slides           # (optional) rebuild only the slides
```

**Option B, notebooks (for the viva walkthrough):** run `jupyter notebook`, open `notebooks/` and run
01 → 02 → 03 → 04 → 05 in order (Kernel → Restart & Run All). Each notebook explains its phase in markdown and
calls the code in `src/`.

Trained models are cached in `models/`. If `models/` already contains the fitted pipelines, notebook 04 and
`run_all.py` reuse them and finish in ~2 minutes; otherwise they train (~30 min). `python run_all.py --no-cache`
forces full retraining. Random seed = 42 everywhere, so results are reproducible.

## Dashboard

`dashboard/app.py` is a Streamlit dashboard that **accepts the project notebooks (.ipynb) and displays them**:

| Tab | What it shows |
|---|---|
| Overview | headline results (best model, test/CV ROC-AUC, recall), notebook health (cells executed, errors, charts), the six phases found |
| Phase explorer | every section of each notebook: explanations, outputs and (optionally) the code |
| Figures | gallery of all charts produced by the notebooks, filterable by phase |
| Leaderboard | the mandatory model-comparison table, a sorted bar chart for any metric, CV vs test scatter |
| Requirements | the project brief's requirements, checked against the notebooks' content |

**Start it** (after `pip install -r requirements.txt`):

* From Jupyter: open `dashboard/Launch_Dashboard.ipynb` and run its cell, or
* from a terminal in the project folder: `streamlit run dashboard/app.py`

A browser tab opens at http://localhost:8501. In the sidebar, upload your executed notebooks
(`notebooks/01_data_cleaning.ipynb` … `05_evaluation.ipynb`) or choose **Project notebooks/ folder**.
Run the notebooks first (Restart & Run All, then save), so their charts and tables are stored inside the .ipynb files.

## Cleaned datasets

Phase 1 writes the cleaned splits to `data/processed/` (gzip-compressed CSV, readable with `pd.read_csv`):
`train_clean.csv.gz`, `val_clean.csv.gz`, `test_clean.csv.gz`, `application_test_clean.csv.gz`.
They are submitted on GCR (not committed to GitHub, because `data/` is git-ignored).

## Key cleaning discoveries

- `DAYS_EMPLOYED = 365243` in 55,374 rows (pensioners / unemployed) → `DAYS_EMPLOYED_ANOM` flag + NaN; the same rows have `ORGANIZATION_TYPE = 'XNA'`.
- `CODE_GENDER = 'XNA'` (4 rows), `NAME_FAMILY_STATUS = 'Unknown'` (2 rows) → NaN → imputed.
- An income of 117,000,000 (skew 392) → Winsorize at the 1st/99th percentile + log1p (skew 0.17).
- 70 columns contain missing values (49 structural, 15 MAR, 6 MCAR). 17 columns with > 60 % missing are dropped, plus 18 duplicate building columns; `EXT_SOURCE_1` (56 % missing) is kept.
- Strict 70/15/15 stratified split before fitting anything; every learned step lives inside the pipeline.

## Anti-leakage guarantees

| Step | Fitted on |
|---|---|
| Missing-column drop list, duplicate-column list | training split only |
| Imputers, Winsorizer caps, scalers, one-hot categories | each CV training fold (inside the pipeline) |
| Target encoding | each training fold with internal 5-fold cross-fitting |
| Random under-sampling | each training fold only (`imblearn.Pipeline`) |
| Hyper-parameters (C, tree depth) and thresholds | validation split |
| Final scores | test split, used once |

## Team

| Member | Roll No. | Main responsibilities |
|---|---|---|
| Member 1 Name | 2XI-XXXX | Cleaning (anomalies, outliers), statistical tests, feature engineering, OLS and logistic suite, explainability |
| Member 2 Name | 2XI-XXXX | Missing taxonomy and split, EDA plots, encoding pipeline, imbalance and tree models, evaluation |
