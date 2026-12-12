"""End-to-end orchestration. Each phase_* function can be called from a notebook or from run_all.py.

Outputs
-------
data/processed/   cleaned train / val / test / application_test (csv.gz)
reports/figures/  all plots
reports/tables/   all tables (csv) + results.json with headline numbers
models/           fitted pipelines (joblib)
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from . import cleaning, config, data_loading, eda, evaluation, features, models
from .preprocessing import build_preprocessor

warnings.filterwarnings("ignore")
T = config.TABLE_DIR
RESULTS = T / "results.json"


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _update_results(**kw):
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    res.update(kw)
    RESULTS.write_text(json.dumps(res, indent=2, default=float))


def _read(name):
    return pd.read_csv(config.PROCESSED_DIR / f"{name}.csv.gz", low_memory=False)


def load_clean_splits(with_features=True):
    out = {}
    for s in ("train", "val", "test", "application_test"):
        df = _read(f"{s}_clean")
        for c in df.columns:
            if df[c].dtype != object and not pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].astype(object)
        out[s] = features.add_features(df) if with_features else df
    return out


# ======================================================================================
# PHASE 1 - DATA CLEANING
# ======================================================================================
def phase1_cleaning():
    _log("PHASE 1 - loading raw data")
    train_raw, test_raw = data_loading.load_raw()
    shapes = data_loading.verify_shapes(train_raw, test_raw)
    shapes.to_csv(T / "p1_shapes.csv", index=False)
    desc = data_loading.load_description()
    _log(f"shapes ok={shapes.match.all()}; data dictionary rows={len(desc)} (latin-1)")
    if not shapes.match.all():
        print("WARNING: received shapes differ from the project brief - check the files from GCR:\n"
              + shapes.to_string(index=False), flush=True)

    anomalies = cleaning.anomaly_report(train_raw)
    anomalies.to_csv(T / "p1_anomalies.csv", index=False)
    rare = cleaning.rare_categories(train_raw)
    rare.to_csv(T / "p1_rare_categories.csv", index=False)
    outl = cleaning.outlier_summary(train_raw)
    outl.to_csv(T / "p1_outliers.csv", index=False)
    eda.outlier_boxplots(train_raw)

    # stateless row-wise fixes (leak-free) -> split -> learned steps on train only
    full = cleaning.fix_anomalies(train_raw)
    app_test = cleaning.fix_anomalies(test_raw)
    tr, va, te = cleaning.stratified_split(full)
    split = cleaning.split_summary({"train": tr, "validation": va, "test": te})
    split.to_csv(T / "p1_split.csv", index=False)

    tax = cleaning.missing_taxonomy(tr)
    tax.to_csv(T / "p1_missing_taxonomy.csv", index=False)
    eda.missing_plot(tax)
    high_missing, redundant = cleaning.columns_to_drop(tr)
    pd.DataFrame({"column": high_missing + redundant,
                  "reason": ["missing > 60% (train)"] * len(high_missing) +
                            ["near-duplicate of _AVG twin (|r|>0.95)"] * len(redundant)}
                 ).to_csv(T / "p1_dropped_columns.csv", index=False)
    drop = high_missing + redundant
    for name, df in (("train", tr), ("val", va), ("test", te), ("application_test", app_test)):
        cleaning.apply_drop(df, drop).to_csv(config.PROCESSED_DIR / f"{name}_clean.csv.gz", index=False)

    _update_results(
        shapes_match=bool(shapes.match.all()),
        n_sentinel=int((train_raw.DAYS_EMPLOYED == config.DAYS_EMPLOYED_SENTINEL).sum()),
        n_cols_missing=int(len(tax)), n_dropped_missing=len(high_missing), n_dropped_redundant=len(redundant),
        n_structural=int((tax.type == "Structural").sum()), n_mar=int((tax.type == "MAR").sum()),
        n_mcar=int((tax.type == "MCAR").sum()),
        clean_shape_train=list(cleaning.apply_drop(tr, drop).shape),
        split_rows={r.split: int(r.rows) for r in split.itertuples()},
    )
    _log(f"PHASE 1 done: dropped {len(high_missing)} high-missing + {len(redundant)} redundant columns")
    return dict(shapes=shapes, anomalies=anomalies, rare=rare, outliers=outl, split=split,
                taxonomy=tax, dropped=drop)


# ======================================================================================
# PHASE 2 - EDA & STATISTICAL TESTING (train split only)
# ======================================================================================
def phase2_eda():
    _log("PHASE 2 - EDA on training split")
    tr = load_clean_splits()["train"]
    imb = eda.target_imbalance(tr)
    eda.kde_plots(tr)
    eda.histograms(tr)
    eda.default_rate_bars(tr)
    eda.binned_default_rate(tr)
    tests = eda.statistical_tests(tr)
    tests.to_csv(T / "p2_statistical_tests.csv", index=False)
    pos, neg = eda.target_correlations(tr)
    pd.DataFrame({"top_positive": pos.index, "r_pos": pos.values.round(4),
                  "top_negative": neg.index, "r_neg": neg.values.round(4)}).to_csv(T / "p2_target_correlations.csv", index=False)
    eda.correlation_heatmap(tr, pos, neg)
    pairs = eda.high_corr_pairs(tr)
    pairs.to_csv(T / "p2_high_corr_pairs.csv", index=False)
    vif = eda.vif_table(tr)
    vif.to_csv(T / "p2_vif.csv", index=False)
    _update_results(imbalance=imb)
    _log("PHASE 2 done")
    return dict(imbalance=imb, tests=tests, pos=pos, neg=neg, pairs=pairs, vif=vif)


# ======================================================================================
# PHASE 3 - FEATURE ENGINEERING + ENCODING PIPELINE
# ======================================================================================
def phase3_features():
    _log("PHASE 3 - feature engineering")
    s = load_clean_splits()
    tr = s["train"]
    fv = features.feature_value_table(tr)
    fv.to_csv(T / "p3_engineered_features.csv", index=False)
    pre = build_preprocessor(tr)
    Xt = pre.fit_transform(tr, tr[config.TARGET])
    names = pre.get_feature_names_out()
    groups = {k: len(v) for k, v in __import__("src.preprocessing", fromlist=["x"]).column_groups(tr).items()}
    blocks = pd.Series([n.split("__")[0] for n in names]).value_counts().to_dict()
    _update_results(n_engineered=len(features.ENGINEERED), n_model_features=int(Xt.shape[1]),
                    input_column_groups=groups, output_blocks=blocks)
    _log(f"PHASE 3 done: {Xt.shape[1]} model features after ColumnTransformer")
    return dict(feature_table=fv, preprocessor=pre, n_features=Xt.shape[1], groups=groups, blocks=blocks)


# ======================================================================================
# PHASE 4 - MODELLING
# ======================================================================================
PARSIMONY_TOL = 0.002   # ~ CV standard deviation of AUC: smaller differences are noise


def choose_hyperparameters(l2_tab, l1_tab, dt_tab, l1_coef):
    """L2: best validation AUC. L1: parsimony ('1-SE-style') rule - the SMALLEST C (strongest
    penalty, sparsest model) whose validation AUC is within PARSIMONY_TOL of the best one."""
    ok = l1_tab[l1_tab.val_auc >= l1_tab.val_auc.max() - PARSIMONY_TOL]
    best_l1_C = float(ok.C.min())
    col = [c for c in l1_coef.columns if float(c) == best_l1_C][0]
    zeroed = l1_coef.index[l1_coef[col] == 0].tolist()
    pd.DataFrame({"zeroed_feature": zeroed}).to_csv(T / "p4_l1_zeroed_features.csv", index=False)
    return {"C_l2": float(l2_tab.loc[l2_tab.val_auc.idxmax(), "C"]), "C_l1": best_l1_C,
            "depth": int(dt_tab.loc[dt_tab.val_auc.idxmax(), "max_depth"]),
            "l1_n_zeroed": len(zeroed), "n_features": int(len(l1_coef)),
            "l1_rule": f"smallest C with val AUC >= best - {PARSIMONY_TOL}"}
def phase4_modeling(use_cache=True):
    _log("PHASE 4 - modelling")
    s = load_clean_splits()
    tr, va, te = s["train"], s["val"], s["test"]
    y_tr, y_va, y_te = tr[config.TARGET], va[config.TARGET], te[config.TARGET]
    X_tr = tr.drop(columns=[config.TARGET, config.ID_COL])
    X_va = va.drop(columns=[config.TARGET, config.ID_COL])
    X_te = te.drop(columns=[config.TARGET, config.ID_COL])

    # Preprocessor fitted on TRAIN only - used for diagnostics and tuning on validation
    pre = build_preprocessor(X_tr)
    A_tr = pre.fit_transform(X_tr, y_tr)
    A_va, A_te = pre.transform(X_va), pre.transform(X_te)
    names = [n for n in pre.get_feature_names_out()]

    # 4.1 OLS diagnostic
    _log("4.1 OLS diagnostic")
    ols, ols_res = models.ols_diagnostic(A_tr, y_tr.values, A_te, y_te.values, X_tr["EXT_SOURCE_MEAN"].values)
    _update_results(ols=ols_res)

    # 4.2 Tune C on the validation split
    tuned_file = T / "p4_tuning.json"
    if use_cache and tuned_file.exists() and (T / "p4_l1_coef_paths.csv").exists():
        tuned = json.loads(tuned_file.read_text())
        # redraw the regularisation figure from the saved coefficient paths (figures may have been deleted)
        l1_tab = pd.read_csv(T / "p4_tuning_l1.csv")
        l2_coef = pd.read_csv(T / "p4_l2_coef_paths.csv", index_col=0)
        l1_coef = pd.read_csv(T / "p4_l1_coef_paths.csv", index_col=0)
        l2_coef.columns = l2_coef.columns.astype(float)
        l1_coef.columns = l1_coef.columns.astype(float)
        models.plot_shrinkage(l2_coef, l1_coef, l1_tab,
                              [["amount__AMT_CREDIT", "amount__AMT_GOODS_PRICE"],
                               ["num__OBS_30_CNT_SOCIAL_CIRCLE", "num__OBS_60_CNT_SOCIAL_CIRCLE"]])
    else:
        _log("4.2 tuning L2 / L1 / tree depth on validation split")
        l2_tab, l2_coef = models.tune_logistic(A_tr, y_tr, A_va, y_va, names, l1=False)
        l1_tab, l1_coef = models.tune_logistic(A_tr, y_tr, A_va, y_va, names, l1=True)
        dt_tab = models.tune_tree_depth(A_tr, y_tr, A_va, y_va)
        l2_tab.to_csv(T / "p4_tuning_l2.csv", index=False)
        l1_tab.to_csv(T / "p4_tuning_l1.csv", index=False)
        dt_tab.to_csv(T / "p4_tuning_tree.csv", index=False)
        l2_coef.to_csv(T / "p4_l2_coef_paths.csv")
        l1_coef.to_csv(T / "p4_l1_coef_paths.csv")
        models.plot_shrinkage(l2_coef, l1_coef, l1_tab,
                              [["amount__AMT_CREDIT", "amount__AMT_GOODS_PRICE"],
                               ["num__OBS_30_CNT_SOCIAL_CIRCLE", "num__OBS_60_CNT_SOCIAL_CIRCLE"]])
        tuned = choose_hyperparameters(l2_tab, l1_tab, dt_tab, l1_coef)
        tuned_file.write_text(json.dumps(tuned, indent=2))
    _update_results(tuning=tuned)
    _log(f"   tuned: {tuned}")

    # 4.3 Cross-validate + fit every model
    specs = models.make_models(X_tr, tuned["C_l2"], tuned["C_l1"], tuned["depth"])
    cv_file = T / "p4_cv_scores.json"
    cv_all = json.loads(cv_file.read_text()) if (use_cache and cv_file.exists()) else {}
    preds = {}
    for name, sp in specs.items():
        mfile = config.MODEL_DIR / (name.split(" (")[0].replace(" ", "_").replace("+", "plus") + ".joblib")
        if use_cache and name in cv_all and mfile.exists():
            fitted = joblib.load(mfile)
            _log(f"   cached: {name}")
        else:
            t = time.time()
            _log(f"   CV {config.N_FOLDS}-fold: {name}")
            cv_all[name] = models.cross_validate_model(sp["pipe"], X_tr, y_tr, n_jobs=sp["cv_jobs"]).tolist()
            fitted = sp["pipe"].fit(X_tr, y_tr)
            joblib.dump(fitted, mfile, compress=3)
            cv_file.write_text(json.dumps(cv_all, indent=2))
            _log(f"      CV AUC {np.mean(cv_all[name]):.4f} ± {np.std(cv_all[name]):.4f}  ({time.time()-t:.0f}s)")
        preds[name] = dict(val=fitted.predict_proba(X_va)[:, 1], test=fitted.predict_proba(X_te)[:, 1],
                           app_test=fitted.predict_proba(s["application_test"].drop(columns=[config.ID_COL]))[:, 1],
                           config=sp["config"], family=sp["family"])

    # OLS in the same table (diagnostic row). scikit-learn's roc_auc scorer refuses regressors,
    # so the 5 folds are run explicitly (same folds, preprocessor re-fitted in every fold).
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import Pipeline

    ols_key = "OLS Linear Regression (diagnostic)"
    if not (use_cache and ols_key in cv_all and not any(np.isnan(cv_all[ols_key]))):
        _log("   CV: OLS")
        scores = []
        for tr_i, va_i in StratifiedKFold(config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE).split(X_tr, y_tr):
            p = Pipeline([("pre", build_preprocessor(X_tr)), ("ols", LinearRegression())])
            p.fit(X_tr.iloc[tr_i], y_tr.iloc[tr_i])
            scores.append(roc_auc_score(y_tr.iloc[va_i], p.predict(X_tr.iloc[va_i])))
        cv_all[ols_key] = scores
        cv_file.write_text(json.dumps(cv_all, indent=2))
    preds["OLS Linear Regression (diagnostic)"] = dict(
        val=np.clip(ols.predict(A_va), 0, 1), test=np.clip(ols.predict(A_te), 0, 1), app_test=None,
        config="OLS on 0/1 target, predictions clipped to [0,1] only for scoring", family="ols")
    joblib.dump({k: {kk: vv for kk, vv in v.items()} for k, v in preds.items()}, config.MODEL_DIR / "predictions.joblib")
    _log("PHASE 4 done")
    return dict(preds=preds, cv=cv_all, tuned=tuned, ols=ols_res)


# ======================================================================================
# PHASE 5 - EVALUATION
# ======================================================================================
def phase5_evaluation():
    _log("PHASE 5 - evaluation on held-out test")
    s = load_clean_splits()
    va, te = s["val"], s["test"]
    y_va, y_te = va[config.TARGET], te[config.TARGET]
    preds = joblib.load(config.MODEL_DIR / "predictions.joblib")
    cv_all = json.loads((T / "p4_cv_scores.json").read_text())

    rows = [evaluation.evaluate(n, p["config"], cv_all.get(n, [np.nan]), y_va, p["val"], y_te, p["test"])
            for n, p in preds.items()]
    # Rank (and choose the best model) by CROSS-VALIDATION AUC, never by the test set:
    # the test set is only used once, to report the final scores.
    lb = pd.DataFrame(rows).sort_values("CV_AUC_mean", ascending=False).reset_index(drop=True)
    lb.to_csv(T / "p5_leaderboard_full.csv", index=False)
    pretty = evaluation.format_leaderboard(lb)
    pretty.to_csv(T / "p5_leaderboard.csv", index=False)
    (T / "p5_leaderboard.md").write_text(pretty.to_markdown(index=False))

    curve_models = {n: p["test"] for n, p in preds.items() if p["family"] != "ols"}
    evaluation.plot_roc_pr(y_te, curve_models)
    evaluation.plot_calibration(y_te, {n: curve_models[n] for n in curve_models
                                       if n in ("LogReg Vanilla (no penalty, no weighting)", "LogReg L2 Ridge (balanced)",
                                                "Random Forest (bagging)", "Decision Tree (depth-constrained)")})

    # winning logistic model -> odds ratios
    log_lb = lb[lb.Model.str.startswith("LogReg")]
    win_lr = log_lb.sort_values("CV_AUC_mean", ascending=False).iloc[0].Model
    mfile = config.MODEL_DIR / (win_lr.split(" (")[0].replace(" ", "_").replace("+", "plus") + ".joblib")
    lr_pipe = joblib.load(mfile)
    orr = evaluation.odds_ratios(lr_pipe, s["train"])
    orr.to_csv(T / "p5_odds_ratios.csv", index=False)
    evaluation.plot_odds_ratios(orr, win_lr)

    # overall winner -> confusion, error analysis, permutation importance, policy table
    best = lb[lb.Model != "OLS Linear Regression (diagnostic)"].iloc[0]
    bp = preds[best.Model]
    evaluation.plot_confusion(y_te, bp["test"], best.Tuned_thr, best.Model)
    prof, seg = evaluation.error_analysis(te, bp["test"], best.Tuned_thr)
    prof.to_csv(T / "p5_error_profile.csv")
    seg.to_csv(T / "p5_error_segments.csv", index=False)
    pol = evaluation.approval_policy_table(y_te, bp["test"])
    pol.to_csv(T / "p5_approval_policy.csv", index=False)

    bfile = config.MODEL_DIR / (best.Model.split(" (")[0].replace(" ", "_").replace("+", "plus") + ".joblib")
    best_pipe = joblib.load(bfile)
    Xte = te.drop(columns=[config.TARGET, config.ID_COL])
    pi = evaluation.permutation_importance_table(best_pipe, Xte, y_te)
    pi.to_csv(T / "p5_permutation_importance.csv", index=False)
    evaluation.plot_permutation(pi, best.Model)

    # optional Kaggle-style submission on application_test.csv
    sub = pd.DataFrame({config.ID_COL: s["application_test"][config.ID_COL], "TARGET": bp["app_test"]})
    sub.to_csv(config.ROOT / "reports" / "submission_application_test.csv", index=False)

    _update_results(best_model=best.Model, best_test_auc=float(best.Test_AUC),
                    best_cv_auc=float(best.CV_AUC_mean), best_thr=float(best.Tuned_thr),
                    winning_logreg=win_lr)
    _log(f"PHASE 5 done. Best: {best.Model} test AUC={best.Test_AUC:.4f}")
    return dict(leaderboard=lb, pretty=pretty, odds=orr, profile=prof, segments=seg, policy=pol,
                perm=pi, best=best.Model, win_lr=win_lr)
