# Requirements checklist

Every requirement in the project brief, and where this repository meets it.
"Report §k" refers to `reports/Final_Report_Short.pdf` (and the Word version): sections 1–6 follow phases 1–6.

## Submission and general rules
| Requirement | Where |
|---|---|
| GitHub repo URL, reproducible notebooks/scripts, cleaned datasets, consolidated PDF report | `notebooks/`, `src/`, `run_all.py`, `data/processed/*.csv.gz` (submitted on GCR), `reports/Final_Report.pdf` |
| Work Distribution page at the beginning | Report page 1 (first page) |
| Python data stack for all processing and modelling | pandas, numpy, scipy, scikit-learn, imbalanced-learn, statsmodels, matplotlib, seaborn |
| Download from GCR and verify shapes | `src/data_loading.py::verify_shapes`, `reports/tables/p1_shapes.csv`, Report §1 |
| Do not commit raw CSVs; `data/` in `.gitignore`; document the download in the README | `.gitignore` (`data/`), README "Dataset download" |
| Diagnose and resolve the data challenges | `reports/tables/p1_anomalies.csv`, Report §1: sentinel, XNA/Unknown, 117 M income, latin-1 dictionary, macOS junk files, near-constant FLAG_MOBIL |

## Phase 1: Data cleaning
| Requirement | Where |
|---|---|
| Record the file names and shapes received | `p1_shapes.csv`, notebook 01 §1.0 |
| Missing % per column; MCAR / MAR / structural | `src/cleaning.py::missing_taxonomy`, `p1_missing_taxonomy.csv`, figure `00_missing_values.png`, Report §1 |
| Justify the drop threshold vs imputation, with missingness flags | Drop > 60 % (train only), keep EXT_SOURCE_1; median/mode imputation + `add_indicator=True` (`src/preprocessing.py`), Report §1 |
| `DAYS_EMPLOYED == 365243` → `DAYS_EMPLOYED_ANOM` + NaN | `src/cleaning.py::fix_anomalies` |
| Negative day counts → positive years; rare categories (XNA) | `fix_anomalies` (AGE_YEARS, YEARS_EMPLOYED, YEARS_ID_PUBLISH, …), `p1_rare_categories.csv` |
| Outliers in AMT_INCOME_TOTAL / AMT_CREDIT via IQR/percentiles; Winsorization / log1p | `p1_outliers.csv`, `00b_outlier_boxplots.png`, `Winsorizer` + log1p in `src/preprocessing.py`, Report §1 |
| Stratified train/val/test split before fitting anything | `src/cleaning.py::stratified_split` (70/15/15), `p1_split.csv`, Report §1 |

## Phase 2: EDA and statistical testing
| Requirement | Where |
|---|---|
| TARGET class plot + maths for why accuracy is invalid | `01_target_imbalance.png`, notebook 02 §2.1, Report §2 |
| KDE / histograms of continuous features | `02_kde_continuous.png`, `03_hist_amounts_raw_vs_log.png` |
| Default-rate bar charts with sample counts | `04_default_rate_categorical.png` (n on every bar), `05_default_rate_deciles.png` |
| Statistical testing | Mann-Whitney U + chi-square/Cramér's V: `p2_statistical_tests.csv`, Report §2 |
| Top +/− correlations with TARGET; heatmap | `06_target_correlations.png`, `07_correlation_heatmap.png`, `p2_target_correlations.csv` |
| Multicollinearity audit | `p2_vif.csv`, `p2_high_corr_pairs.csv`, Report §2 |

## Phase 3: Features, encoding, imbalance
| Requirement | Where |
|---|---|
| At least 5 engineered features, justified and useful | 15 features in `src/features.py`; univariate AUC + quintile default rates in `p3_engineered_features.csv`; CREDIT_TERM is among the top-3 features in permutation importance |
| ColumnTransformer: OHE (low-card), in-fold target/frequency encoding (high-card), RobustScaler | `src/preprocessing.py::build_preprocessor` (TargetEncoder with 5-fold cross-fitting + FrequencyEncoder for ORGANIZATION_TYPE / OCCUPATION_TYPE) |
| Class-imbalance handling | class weights, in-fold RandomUnderSampler, threshold tuning; compared in the leaderboard |

## Phase 4: Modelling
| Requirement | Where |
|---|---|
| OLS: out-of-range predictions, heteroscedasticity, outlier sensitivity | `src/models.py::ols_diagnostic`, `08_ols_diagnostic.png`, Report §4 (11.9 % < 0, Breusch-Pagan p ≈ 0, slope +67 % vs 0 %) |
| Vanilla logistic (unregularised MLE) | `C=inf`, no weights |
| L2: tune C + shrinkage under multicollinearity | `p4_tuning_l2.csv`, `09_regularisation_paths.png` (left + middle), Report §4 |
| L1: report the zeroed-out predictors | `p4_l1_zeroed_features.csv` (103 of 188), Report §4 |
| Depth-constrained decision tree | depth tuned on validation (`p4_tuning_tree.csv`) |
| Random forest | `src/models.py::make_models` |

## Phase 5: Evaluation and explainability
| Requirement | Where |
|---|---|
| Every model evaluated on the held-out test set | 7 models (incl. the OLS diagnostic), `p5_leaderboard_full.csv` |
| Table: model + configuration; CV mean ± std and test ROC-AUC; P/R/F1 @0.50 and tuned; log-loss / Brier | `p5_leaderboard.csv` / `.md`, README, Report §5 |
| Combined ROC and PR curves (logistic vs trees) | `10_roc_pr_curves.png`, Report §5 |
| Odds ratios from the winning logistic model, interpreted | `p5_odds_ratios.csv`, `13_odds_ratios.png`, Report §5 |
| Error analysis | `12_confusion_matrix.png`, `p5_error_profile.csv`, `p5_error_segments.csv`, Report §5 |
| Transparent credit decisions | `p5_approval_policy.csv`, Report §5 |

## Phase 6: Documentation
| Requirement | Where |
|---|---|
| Folders `notebooks/`, `src/`, `reports/`, `slides/` | repository root |
| Pinned `requirements.txt` | tested in a fresh Python 3.11 environment; wheels resolve for Windows/macOS, Python 3.11–3.13 |
| README: setup, dataset download, final leaderboard | `README.md` |
| Meaningful commit history from both members | **Your task:** commit the parts each member owns (see the Work Distribution page) |
| Viva: cleaning discoveries, EDA statistics, live walkthrough | notebooks 01–05, `slides/Viva_Presentation.pptx`, dashboard |

## Instructor note (GCR)
| Requirement | Where |
|---|---|
| Upload the cleaned dataset files | `data/processed/train_clean.csv.gz`, `val_clean.csv.gz`, `test_clean.csv.gz`, `application_test_clean.csv.gz` |
| The work should be in notebooks | `notebooks/01_data_cleaning.ipynb` … `05_evaluation.ipynb` (executed, outputs saved) |
| A dashboard that accepts the notebook and displays it | `dashboard/app.py` (Streamlit): upload the .ipynb files → overview, phase explorer, figures, leaderboard, requirement check; start with `dashboard/Launch_Dashboard.ipynb` |
