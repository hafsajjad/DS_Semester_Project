"""Phase 4 - Binary classification modelling.

Every model is a full pipeline:  preprocessor -> [optional resampler] -> classifier.
cross_validate() therefore re-fits imputers, Winsorizer caps, encoders, scalers and resamplers
inside each training fold only (strict anti-leakage).
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config
from .preprocessing import build_preprocessor

RS = config.RANDOM_STATE


# --------------------------------------------------------------------------------------
# 1. Diagnostic experiment: why OLS linear regression fails for a binary target
# --------------------------------------------------------------------------------------
def ols_diagnostic(Xtr, ytr, Xte, yte, ext_tr):
    """Xtr/Xte: preprocessed matrices. ext_tr: raw EXT_SOURCE_MEAN of train (for the 1-D demo)."""
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan

    ols = LinearRegression().fit(Xtr, ytr)
    pred = ols.predict(Xte)
    res = {
        "pct_pred_below_0": 100 * (pred < 0).mean(),
        "pct_pred_above_1": 100 * (pred > 1).mean(),
        "min_pred": pred.min(), "max_pred": pred.max(),
        "test_auc": roc_auc_score(yte, pred),
    }

    # Heteroscedasticity: residual variance of a 0/1 target is p(1-p) -> depends on fitted value
    fitted_tr = ols.predict(Xtr)
    resid = ytr - fitted_tr
    rng = np.random.RandomState(RS)
    idx = rng.choice(len(ytr), size=min(30_000, len(ytr)), replace=False)
    bp_lm, bp_p, _, _ = het_breuschpagan(np.asarray(resid)[idx], sm.add_constant(fitted_tr[idx]))
    res["breusch_pagan_LM"] = bp_lm
    res["breusch_pagan_p"] = bp_p

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    ax = axes[0]
    ax.hist(pred, bins=120, color="grey")
    ax.axvspan(pred.min(), 0, color="red", alpha=0.15)
    ax.axvspan(1, max(1.05, pred.max()), color="red", alpha=0.15)
    ax.set_title(f"OLS predictions on test: {res['pct_pred_below_0']:.2f}% < 0, "
                 f"{res['pct_pred_above_1']:.3f}% > 1")
    ax.set_xlabel("Predicted 'probability'")

    ax = axes[1]
    fb = pd.qcut(fitted_tr, 30, duplicates="drop")
    g = pd.DataFrame({"f": fitted_tr, "r": resid, "b": fb}).groupby("b", observed=True)
    ax.scatter(fitted_tr[idx[:6000]], np.asarray(resid)[idx[:6000]], s=3, alpha=0.25, color="grey")
    ax.plot(g["f"].mean(), g["r"].std(), color="red", marker="o", label="residual SD per bin (~ sqrt(p(1-p)))")
    ax.set_title(f"Residuals vs fitted - heteroscedastic\n(Breusch-Pagan LM={bp_lm:,.0f}, p={bp_p:.1e})")
    ax.set_xlabel("Fitted value")
    ax.set_ylabel("Residual")
    ax.legend()

    # 1-D outlier sensitivity demo on the strongest feature
    ax = axes[2]
    x = np.asarray(ext_tr)
    keep = np.where(~np.isnan(x))[0]
    pick = rng.choice(keep, size=min(20_000, len(keep)), replace=False)
    x1, y1 = x[pick], np.asarray(ytr)[pick]
    grid = np.linspace(0, 1, 200).reshape(-1, 1)
    lin = LinearRegression().fit(x1.reshape(-1, 1), y1)
    log = LogisticRegression().fit(x1.reshape(-1, 1), y1)
    # add 1 % extreme leverage points: a mis-scaled score (x = 3, e.g. a data-entry error) for
    # clients who REPAID (y = 0). They are "easy" for logistic regression (near-zero gradient),
    # but OLS minimises squared error and its line is dragged towards them.
    n_out = int(0.01 * len(x1))
    x2 = np.concatenate([x1, np.full(n_out, 3.0)])
    y2 = np.concatenate([y1, np.zeros(n_out)])
    lin2 = LinearRegression().fit(x2.reshape(-1, 1), y2)
    log2 = LogisticRegression().fit(x2.reshape(-1, 1), y2)
    ax.scatter(x1[:3000], y1[:3000] + rng.uniform(-0.03, 0.03, 3000), s=2, alpha=0.2, color="grey")
    ax.plot(grid, lin.predict(grid), "b-", label="OLS")
    ax.plot(grid, lin2.predict(grid), "b--", label="OLS + 1% outliers")
    ax.plot(grid, log.predict_proba(grid)[:, 1], "r-", label="Logistic")
    ax.plot(grid, log2.predict_proba(grid)[:, 1], "r--", label="Logistic + 1% outliers")
    ax.axhline(0, color="k", lw=0.6)
    ax.axhline(1, color="k", lw=0.6)
    ax.set_xlabel("EXT_SOURCE_MEAN (outliers placed at x = 3, off-axis)")
    ax.set_title("Outlier sensitivity: 1% extreme points (x=3, y=0)\nswing the OLS line; logistic barely moves")
    ax.legend(fontsize=8)
    res["ols_slope_clean"] = lin.coef_[0]
    res["ols_slope_outliers"] = lin2.coef_[0]
    res["ols_slope_change_%"] = 100 * (lin2.coef_[0] - lin.coef_[0]) / abs(lin.coef_[0])
    res["logit_slope_clean"] = log.coef_[0, 0]
    res["logit_slope_outliers"] = log2.coef_[0, 0]
    res["logit_slope_change_%"] = 100 * (log2.coef_[0, 0] - log.coef_[0, 0]) / abs(log.coef_[0, 0])
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "08_ols_diagnostic.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return ols, res


# --------------------------------------------------------------------------------------
# 2. Hyper-parameter tuning on the VALIDATION split (preprocessor fitted on train only)
# --------------------------------------------------------------------------------------
def tune_logistic(Xtr, ytr, Xva, yva, feature_names, l1=False,
                  grid=(0.0005, 0.002, 0.01, 0.05, 0.25, 1.0)):
    rows, coefs = [], {}
    for C in grid:
        kw = dict(C=C, class_weight="balanced", random_state=RS)
        if l1:
            kw.update(l1_ratio=1.0, solver="saga", tol=1e-3, max_iter=300)
        else:
            kw.update(max_iter=2000)
        t = time.time()
        m = LogisticRegression(**kw).fit(Xtr, ytr)
        auc = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
        coefs[C] = m.coef_.ravel()
        rows.append({"C": C, "val_auc": auc, "n_zero_coef": int((m.coef_ == 0).sum()),
                     "l2_norm_coef": float(np.linalg.norm(m.coef_)), "fit_sec": time.time() - t})
        print(f"   {'L1' if l1 else 'L2'} C={C:<7} val AUC={auc:.4f} zeros={rows[-1]['n_zero_coef']}", flush=True)
    tab = pd.DataFrame(rows)
    coef_df = pd.DataFrame(coefs, index=feature_names)
    return tab, coef_df


def plot_shrinkage(l2_coef: pd.DataFrame, l1_coef: pd.DataFrame, l1_tab: pd.DataFrame, collinear_groups):
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    Cs = l2_coef.columns.values
    ax = axes[0]
    top = l2_coef[Cs.max()].abs().sort_values(ascending=False).head(12).index
    for f in top:
        ax.plot(Cs, l2_coef.loc[f], marker=".", label=f.split("__")[-1][:28])
    ax.set_xscale("log")
    ax.set_title("L2 (Ridge) coefficient paths - shrink towards 0 as C falls")
    ax.set_xlabel("C (inverse regularisation strength)")
    ax.legend(fontsize=6, ncol=2)

    ax = axes[1]
    for grp in collinear_groups:
        for f in grp:
            if f in l2_coef.index:
                ax.plot(Cs, l2_coef.loc[f], marker="o", label=f.split("__")[-1])
    ax.set_xscale("log")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Collinear pairs under L2: large opposite-sign\ncoefficients at high C are pulled together")
    ax.set_xlabel("C")
    ax.legend(fontsize=7)

    ax = axes[2]
    ax.plot(l1_tab["C"], l1_tab["n_zero_coef"], marker="o", color="purple")
    ax.set_xscale("log")
    ax.set_title(f"L1 (Lasso) sparsity: zeroed coefficients vs C\n(of {len(l1_coef)} features)")
    ax.set_xlabel("C")
    ax.set_ylabel("# coefficients exactly 0")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "09_regularisation_paths.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def tune_tree_depth(Xtr, ytr, Xva, yva, depths=(3, 4, 5, 6, 8, 10, 12)):
    rows = []
    for d in depths:
        m = DecisionTreeClassifier(max_depth=d, min_samples_leaf=100, class_weight="balanced",
                                   random_state=RS).fit(Xtr, ytr)
        rows.append({"max_depth": d, "train_auc": roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1]),
                     "val_auc": roc_auc_score(yva, m.predict_proba(Xva)[:, 1])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 3. Model zoo
# --------------------------------------------------------------------------------------
def make_models(X_example: pd.DataFrame, best_C_l2: float, best_C_l1: float, best_depth: int):
    pre = lambda: build_preprocessor(X_example)
    specs = {
        "LogReg Vanilla (no penalty, no weighting)": dict(
            pipe=Pipeline([("pre", pre()), ("clf", LogisticRegression(C=np.inf, max_iter=2000))]),
            family="logistic", cv_jobs=2,
            config="C=inf (pure MLE), class_weight=None"),
        "LogReg L2 Ridge (balanced)": dict(
            pipe=Pipeline([("pre", pre()), ("clf", LogisticRegression(C=best_C_l2, class_weight="balanced",
                                                                      max_iter=2000))]),
            family="logistic", cv_jobs=2,
            config=f"L2, C={best_C_l2}, class_weight=balanced"),
        "LogReg L1 Lasso (balanced)": dict(
            pipe=Pipeline([("pre", pre()), ("clf", LogisticRegression(C=best_C_l1, l1_ratio=1.0, solver="saga",
                                                                      tol=1e-3, max_iter=300,
                                                                      class_weight="balanced",
                                                                      random_state=RS))]),
            family="logistic", cv_jobs=2,
            config=f"L1, C={best_C_l1}, saga, class_weight=balanced"),
        "LogReg L2 + RandomUnderSampler": dict(
            pipe=ImbPipeline([("pre", pre()), ("rus", RandomUnderSampler(random_state=RS)),
                              ("clf", LogisticRegression(C=best_C_l2, max_iter=2000))]),
            family="logistic", cv_jobs=2,
            config=f"L2, C={best_C_l2}, in-fold random under-sampling to 1:1"),
        "Decision Tree (depth-constrained)": dict(
            pipe=Pipeline([("pre", pre()), ("clf", DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=100,
                                                                          class_weight="balanced",
                                                                          random_state=RS))]),
            family="tree", cv_jobs=2,
            config=f"max_depth={best_depth}, min_samples_leaf=100, class_weight=balanced"),
        "Random Forest (bagging)": dict(
            pipe=Pipeline([("pre", pre()), ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=14, min_samples_leaf=50, max_features="sqrt", max_samples=0.3,
                class_weight="balanced_subsample", n_jobs=2, random_state=RS))]),
            family="tree", cv_jobs=1,
            config="300 trees, max_depth=14, leaf>=50, sqrt features, 30% bootstrap, balanced_subsample"),
    }
    return specs


def cross_validate_model(pipe, X, y, n_jobs=1):
    cv = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=RS)
    r = cross_validate(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=n_jobs, error_score="raise")
    return r["test_score"]
