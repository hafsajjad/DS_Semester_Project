"""Phase 5 - Evaluation, threshold optimisation & explainability.

* Thresholds are tuned on the VALIDATION split (never on test).
* Every model is then scored ONCE on the held-out TEST split.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             log_loss, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

from . import config


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = np.nanargmax(f1[:-1])
    return float(thr[i])


def class1_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return (precision_score(y, pred, zero_division=0), recall_score(y, pred, zero_division=0),
            f1_score(y, pred, zero_division=0))


def evaluate(name, cfg, cv_scores, y_val, p_val, y_test, p_test):
    thr = best_f1_threshold(y_val, p_val)
    pc = np.clip(p_test, 1e-6, 1 - 1e-6)
    p5, r5, f5 = class1_metrics(y_test, p_test, 0.5)
    pt, rt, ft = class1_metrics(y_test, p_test, thr)
    return {
        "Model": name, "Configuration": cfg,
        "CV_AUC_mean": np.mean(cv_scores), "CV_AUC_std": np.std(cv_scores),
        "Test_AUC": roc_auc_score(y_test, p_test),
        "PR_AUC": average_precision_score(y_test, p_test),
        "Prec@0.50": p5, "Rec@0.50": r5, "F1@0.50": f5,
        "Tuned_thr": thr, "Prec@tuned": pt, "Rec@tuned": rt, "F1@tuned": ft,
        "LogLoss": log_loss(y_test, pc), "Brier": brier_score_loss(y_test, pc),
    }


def format_leaderboard(lb: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "Model": lb["Model"],
        "Configuration (algorithm / imbalance / regularization)": lb["Configuration"],
        "CV ROC-AUC (mean ± std)": [f"{m:.4f} ± {s:.4f}" if not np.isnan(m) else "n/a"
                                    for m, s in zip(lb.CV_AUC_mean, lb.CV_AUC_std)],
        "Test ROC-AUC": lb.Test_AUC.round(4),
        "P / R / F1 @0.50": [f"{a:.3f} / {b:.3f} / {c:.3f}" for a, b, c in zip(lb["Prec@0.50"], lb["Rec@0.50"], lb["F1@0.50"])],
        "Tuned thr": lb.Tuned_thr.round(3),
        "P / R / F1 @tuned": [f"{a:.3f} / {b:.3f} / {c:.3f}" for a, b, c in zip(lb["Prec@tuned"], lb["Rec@tuned"], lb["F1@tuned"])],
        "Log-Loss": lb.LogLoss.round(4),
        "Brier": lb.Brier.round(4),
    })
    return out


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------
def plot_roc_pr(y_test, probs: dict):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    base = y_test.mean()
    for name, p in probs.items():
        ls = "-" if "LogReg" in name else "--"
        fpr, tpr, _ = roc_curve(y_test, p)
        axes[0].plot(fpr, tpr, ls, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})")
        pr, rc, _ = precision_recall_curve(y_test, p)
        axes[1].plot(rc, pr, ls, label=f"{name} (AP={average_precision_score(y_test, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[0].set(title="Combined ROC curves - held-out test set", xlabel="False positive rate",
                ylabel="True positive rate (recall)")
    axes[1].axhline(base, color="k", ls=":", lw=0.8, label=f"No-skill baseline ({base:.3f})")
    axes[1].set(title="Combined Precision-Recall curves - held-out test set", xlabel="Recall",
                ylabel="Precision")
    for ax in axes:
        ax.legend(fontsize=7.5, loc="lower right" if ax is axes[0] else "upper right")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "10_roc_pr_curves.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(y_test, probs: dict):
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, p in probs.items():
        fr, mp = calibration_curve(y_test, p, n_bins=15, strategy="quantile")
        ax.plot(mp, fr, marker=".", label=name)
    ax.plot([0, 1], [0, 1], "k:", label="perfect")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed default rate",
           title="Calibration (reliability) curves - test set")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "11_calibration.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y, p, thr, name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, t, ttl in ((axes[0], 0.5, "threshold 0.50"), (axes[1], thr, f"tuned threshold {thr:.3f}")):
        cm = confusion_matrix(y, (p >= t).astype(int))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}\n({100*v/cm.sum():.1f}%)", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Pred repaid", "Pred default"])
        ax.set_yticks([0, 1], ["True repaid", "True default"])
        ax.set_title(ttl)
        ax.grid(False)
    fig.suptitle(f"Confusion matrices - {name} (test set)")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "12_confusion_matrix.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Explainability
# --------------------------------------------------------------------------------------
def odds_ratios(fitted_pipe, X_train: pd.DataFrame, k=15) -> pd.DataFrame:
    """Odds ratios exp(beta).

    Numeric inputs are robust-scaled, so exp(beta) = change in odds for a one-IQR increase.
    One-hot blocks keep every level, so a level's coefficient is only identified RELATIVE to the
    other levels of the same variable (adding a constant to all of them gives the same model).
    We therefore report each level against the variable's most frequent level (the reference):
    OR = exp(beta_level - beta_reference). This is exact for the model's predictions.
    """
    pre = fitted_pipe.named_steps["pre"]
    clf = fitted_pipe.named_steps["clf"]
    names = list(pre.get_feature_names_out())
    coef = pd.Series(clf.coef_.ravel(), index=names)
    rel = coef.copy()
    label = pd.Series([n.split("__", 1)[1] for n in names], index=names)
    in_cols = {name: cols for name, _, cols in pre.transformers_}
    for block in ("cat_mode", "cat_missing"):
        ohe = pre.named_transformers_[block].named_steps["ohe"]
        out_names = [f"{block}__{n}" for n in ohe.get_feature_names_out(in_cols[block])]
        for col in in_cols[block]:
            cols = [n for n in out_names if n.startswith(f"{block}__{col}_")]
            mode = X_train[col].fillna("Missing").mode().iloc[0]
            ref = f"{block}__{col}_{mode}"
            if ref not in coef.index:
                continue
            for c in cols:
                rel[c] = coef[c] - coef[ref]
                label[c] = f"{c.split('__', 1)[1].replace('infrequent_sklearn', 'rare levels')} (vs {mode})"
            rel = rel.drop(ref)
            label = label.drop(ref)
    df = pd.DataFrame({"feature": label.values, "coef": rel.values, "odds_ratio": np.exp(rel.values)})
    df = df[df.coef.abs() > 1e-9]
    up = df.sort_values("coef", ascending=False).head(k)
    down = df.sort_values("coef").head(k)
    out = pd.concat([up, down]).reset_index(drop=True)
    out["effect"] = np.where(out.coef > 0, "raises default odds", "lowers default odds")
    out["pct_change_in_odds"] = 100 * (out.odds_ratio - 1)
    return out


def plot_odds_ratios(orr: pd.DataFrame, name: str):
    d = orr.sort_values("odds_ratio")
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.barh(d.feature, d.odds_ratio, color=["#C44E52" if v > 1 else "#4C72B0" for v in d.odds_ratio])
    ax.axvline(1, color="black", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Odds ratio (log scale) per 1-unit change of the scaled feature")
    ax.set_title(f"Odds ratios - {name}\n(>1 raises, <1 lowers the odds of default)")
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "13_odds_ratios.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def permutation_importance_table(fitted_pipe, X, y, n=8000, repeats=2):
    Xs = X.sample(n, random_state=config.RANDOM_STATE)
    ys = y.loc[Xs.index]
    r = permutation_importance(fitted_pipe, Xs, ys, scoring="roc_auc", n_repeats=repeats,
                               random_state=config.RANDOM_STATE, n_jobs=1)
    return (pd.DataFrame({"feature": Xs.columns, "AUC_drop_mean": r.importances_mean,
                          "AUC_drop_std": r.importances_std})
            .sort_values("AUC_drop_mean", ascending=False).reset_index(drop=True))


def plot_permutation(pi: pd.DataFrame, name, k=20):
    d = pi.head(k)[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(d.feature, d.AUC_drop_mean, xerr=d.AUC_drop_std, color="#55A868")
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title(f"Permutation importance (raw features) - {name}")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "14_permutation_importance.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Error analysis & credit decisions
# --------------------------------------------------------------------------------------
def error_analysis(test_df: pd.DataFrame, p, thr):
    d = test_df.copy()
    d["p"] = p
    d["pred"] = (p >= thr).astype(int)
    y = d[config.TARGET]
    d["outcome"] = np.select([(y == 1) & (d.pred == 1), (y == 1) & (d.pred == 0),
                              (y == 0) & (d.pred == 1), (y == 0) & (d.pred == 0)],
                             ["TP (caught default)", "FN (missed default)",
                              "FP (rejected good client)", "TN (approved good client)"], default="?")
    cols = ["EXT_SOURCE_MEAN", "EXT_SOURCE_COUNT", "AGE_YEARS", "YEARS_EMPLOYED", "AMT_INCOME_TOTAL",
            "AMT_CREDIT", "CREDIT_TERM", "DAYS_EMPLOYED_ANOM", "p"]
    profile = d.groupby("outcome")[cols].median().round(3)
    profile.insert(0, "count", d.groupby("outcome").size())

    seg_rows = []
    d["AGE_BAND"] = pd.cut(d.AGE_YEARS, [0, 30, 40, 50, 60, 100], labels=["<30", "30-40", "40-50", "50-60", "60+"])
    d["EXT1_MISSING"] = d.EXT_SOURCE_1.isna() if "EXT_SOURCE_1" in d else False
    for seg in ["NAME_INCOME_TYPE", "AGE_BAND", "CODE_GENDER", "NAME_CONTRACT_TYPE", "EXT1_MISSING"]:
        for lvl, g in d.groupby(seg, observed=True):
            if len(g) < 200 or g[config.TARGET].sum() < 10:
                continue
            seg_rows.append({
                "segment": seg, "level": str(lvl), "n": len(g),
                "default_rate_%": 100 * g[config.TARGET].mean(),
                "recall_%": 100 * recall_score(g[config.TARGET], g.pred, zero_division=0),
                "false_positive_rate_%": 100 * ((g.pred == 1) & (g[config.TARGET] == 0)).sum() / max(1, (g[config.TARGET] == 0).sum()),
                "AUC": roc_auc_score(g[config.TARGET], g.p) if g[config.TARGET].nunique() == 2 else np.nan,
            })
    seg = pd.DataFrame(seg_rows).round(2)
    return profile, seg


def approval_policy_table(y, p, cutoffs=(0.05, 0.10, 0.15, 0.20, 0.30, 0.40)):
    """Business translation: reject the riskiest X % of applicants, what happens?"""
    order = np.argsort(-p)
    y = np.asarray(y)[order]
    n = len(y)
    rows = []
    for c in cutoffs:
        k = int(c * n)
        rej, acc = y[:k], y[k:]
        rows.append({"reject_riskiest_%": int(100 * c), "approval_rate_%": 100 * (1 - c),
                     "defaults_caught_%": 100 * rej.sum() / y.sum(),
                     "default_rate_in_rejected_%": 100 * rej.mean(),
                     "default_rate_in_approved_%": 100 * acc.mean(),
                     "portfolio_default_rate_no_model_%": 100 * y.mean()})
    return pd.DataFrame(rows).round(2)
