"""Phase 2 - Exploratory Data Analysis & statistical testing.

EDA is run on the TRAINING split only, so nothing we "learn by looking" comes from the
validation or test data.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from . import config

sns.set_theme(style="whitegrid", context="notebook")
C0, C1 = "#4C72B0", "#C44E52"   # repaid / default colours


def _save(fig, name):
    path = config.FIG_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------
# 1. Target imbalance
# --------------------------------------------------------------------------------------
def target_imbalance(train: pd.DataFrame):
    vc = train[config.TARGET].value_counts().sort_index()
    p1 = vc[1] / vc.sum()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Repaid (0)", "Default (1)"], vc.values, color=[C0, C1])
    for b, n in zip(bars, vc.values):
        ax.text(b.get_x() + b.get_width() / 2, n, f"{n:,}\n({100*n/vc.sum():.2f}%)",
                ha="center", va="bottom")
    ax.set_ylabel("Applications")
    ax.set_title(f"TARGET class split - imbalance ratio {vc[0]/vc[1]:.1f} : 1")
    ax.set_ylim(0, vc.max() * 1.18)
    _save(fig, "01_target_imbalance.png")
    return {
        "n_repaid": int(vc[0]), "n_default": int(vc[1]), "default_rate": p1,
        "imbalance_ratio": vc[0] / vc[1],
        # A model that always predicts 0 has accuracy = 1 - p1 but recall(1) = 0
        "naive_accuracy": 1 - p1,
    }


# --------------------------------------------------------------------------------------
# 2. Univariate & bivariate risk profiling
# --------------------------------------------------------------------------------------
KEY_CONTINUOUS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AGE_YEARS",
                  "YEARS_EMPLOYED", "AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_ANNUITY"]


def kde_plots(train: pd.DataFrame, cols=KEY_CONTINUOUS):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, c in zip(axes.ravel(), cols):
        d = train[[c, config.TARGET]].dropna()
        x = d[c]
        log = c.startswith("AMT_")
        if log:
            x = np.log1p(x.clip(upper=x.quantile(0.999)))
        for t, col, lab in ((0, C0, "Repaid"), (1, C1, "Default")):
            sns.kdeplot(x[d[config.TARGET] == t], ax=ax, fill=True, alpha=0.3, color=col,
                        label=lab, common_norm=False, warn_singular=False)
        med0, med1 = x[d[config.TARGET] == 0].median(), x[d[config.TARGET] == 1].median()
        ax.axvline(med0, color=C0, ls="--", lw=1)
        ax.axvline(med1, color=C1, ls="--", lw=1)
        ax.set_title(("log1p " if log else "") + c, fontsize=10)
        ax.set_xlabel("")
        ax.legend(fontsize=8)
    fig.suptitle("Distributions of key continuous features by TARGET (dashed = medians)", y=1.01)
    fig.tight_layout()
    _save(fig, "02_kde_continuous.png")


def histograms(train: pd.DataFrame):
    """Histograms of the raw amount columns: shows the extreme right skew that motivates log1p."""
    cols = ["AMT_INCOME_TOTAL", "AMT_CREDIT"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for i, c in enumerate(cols):
        s = train[c].dropna()
        axes[0, i].hist(s, bins=100, color="grey")
        axes[0, i].set_title(f"{c} raw (skew={stats.skew(s):.1f})")
        axes[0, i].set_yscale("log")
        axes[1, i].hist(np.log1p(s), bins=100, color=C0)
        axes[1, i].set_title(f"log1p({c}) (skew={stats.skew(np.log1p(s)):.2f})")
    fig.tight_layout()
    _save(fig, "03_hist_amounts_raw_vs_log.png")


KEY_CATEGORICAL = ["NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE", "CODE_GENDER", "NAME_CONTRACT_TYPE",
                   "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "ORGANIZATION_TYPE"]


def default_rate_bars(train: pd.DataFrame, cols=KEY_CATEGORICAL, top=12):
    overall = train[config.TARGET].mean()
    fig, axes = plt.subplots(4, 2, figsize=(16, 20))
    for ax, c in zip(axes.ravel(), cols):
        g = (train.assign(_c=train[c].fillna("Missing"))
             .groupby("_c")[config.TARGET].agg(["mean", "size"]).sort_values("mean", ascending=False))
        g = g[g["size"] >= 30].head(top)
        ax.barh(g.index.astype(str), 100 * g["mean"], color=[C1 if m > overall else C0 for m in g["mean"]])
        for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
            ax.text(100 * m, i, f" {100*m:.1f}%  (n={n:,})", va="center", fontsize=8)
        ax.axvline(100 * overall, color="black", ls="--", lw=1)
        ax.invert_yaxis()
        ax.set_title(f"Default rate by {c}  (dashed = overall {100*overall:.1f}%)", fontsize=10)
        ax.set_xlim(0, 100 * g["mean"].max() * 1.45)
        ax.set_xlabel("Default rate (%)")
    fig.tight_layout()
    _save(fig, "04_default_rate_categorical.png")


def binned_default_rate(train: pd.DataFrame):
    """Default rate across deciles of the strongest continuous drivers."""
    cols = ["EXT_SOURCE_2", "EXT_SOURCE_3", "AGE_YEARS", "YEARS_EMPLOYED"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for ax, c in zip(axes, cols):
        d = train[[c, config.TARGET]].dropna()
        d["bin"] = pd.qcut(d[c], 10, duplicates="drop")
        g = d.groupby("bin", observed=True)[config.TARGET].mean() * 100
        ax.plot(range(len(g)), g.values, marker="o", color=C1)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([f"{iv.mid:.2f}" if c.startswith("EXT") else f"{iv.mid:.0f}" for iv in g.index],
                           rotation=45, fontsize=8)
        ax.set_title(f"Default rate by {c} decile")
        ax.set_ylabel("Default rate (%)")
    fig.tight_layout()
    _save(fig, "05_default_rate_deciles.png")


# --------------------------------------------------------------------------------------
# 3. Statistical tests
# --------------------------------------------------------------------------------------
def cramers_v(ct):
    chi2 = stats.chi2_contingency(ct)[0]
    n = ct.values.sum()
    r, k = ct.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))


def statistical_tests(train: pd.DataFrame) -> pd.DataFrame:
    """Mann-Whitney U (continuous) and chi-square + Cramer's V (categorical) vs TARGET.

    Mann-Whitney is used instead of the t-test because the features are heavily skewed.
    Effect size for Mann-Whitney is the rank-biserial correlation r = 1 - 2U/(n1*n2).
    With ~215k rows almost everything is 'significant', so we rank by EFFECT SIZE.
    """
    y = train[config.TARGET]
    rows = []
    for c in KEY_CONTINUOUS + ["CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM",
                               "EXT_SOURCE_MEAN", "EMPLOYED_AGE_RATIO", "REGION_POPULATION_RELATIVE"]:
        if c not in train:
            continue
        a, b = train.loc[y == 1, c].dropna(), train.loc[y == 0, c].dropna()
        u, p = stats.mannwhitneyu(a, b)
        rows.append({"feature": c, "test": "Mann-Whitney U", "statistic": u, "p_value": p,
                     "effect_size": 1 - 2 * u / (len(a) * len(b)), "effect_metric": "rank-biserial r",
                     "median_default": a.median(), "median_repaid": b.median()})
    for c in KEY_CATEGORICAL + ["FLAG_OWN_CAR", "FLAG_OWN_REALTY", "DAYS_EMPLOYED_ANOM"]:
        ct = pd.crosstab(train[c].fillna("Missing"), y)
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        rows.append({"feature": c, "test": f"Chi-square (dof={dof})", "statistic": chi2, "p_value": p,
                     "effect_size": cramers_v(ct), "effect_metric": "Cramer's V",
                     "median_default": np.nan, "median_repaid": np.nan})
    out = pd.DataFrame(rows)
    out["significant_(p<0.001)"] = out["p_value"] < 1e-3
    out["abs_effect"] = out["effect_size"].abs()
    return out.sort_values("abs_effect", ascending=False).drop(columns="abs_effect").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# 4. Correlation & multicollinearity
# --------------------------------------------------------------------------------------
def target_correlations(train: pd.DataFrame, k=15):
    num = train.select_dtypes(include=np.number).drop(columns=[config.ID_COL], errors="ignore")
    corr = num.corr()[config.TARGET].drop(config.TARGET).dropna().sort_values()
    neg, pos = corr.head(k), corr.tail(k)[::-1]
    fig, ax = plt.subplots(figsize=(9, 9))
    both = pd.concat([pos, neg[::-1]])
    ax.barh(both.index, both.values, color=[C1 if v > 0 else C0 for v in both.values])
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(f"Top {k} positive and negative Pearson correlations with TARGET")
    ax.set_xlabel("Correlation with TARGET")
    _save(fig, "06_target_correlations.png")
    return pos, neg


def correlation_heatmap(train: pd.DataFrame, pos, neg):
    cols = list(pos.index[:10]) + list(neg.index[:10]) + [config.TARGET]
    cm = train[cols].corr()
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(cm, cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 7},
                square=True, cbar_kws={"shrink": 0.7}, ax=ax)
    ax.set_title("Correlation heatmap: top-20 TARGET-correlated features")
    _save(fig, "07_correlation_heatmap.png")
    return cm


def high_corr_pairs(train: pd.DataFrame, threshold=0.8):
    num = train.select_dtypes(include=np.number).drop(columns=[config.ID_COL, config.TARGET], errors="ignore")
    cm = num.corr().abs()
    upper = cm.where(np.triu(np.ones(cm.shape, dtype=bool), k=1))
    pairs = upper.stack().reset_index()
    pairs.columns = ["feature_a", "feature_b", "abs_corr"]
    return pairs[pairs.abs_corr > threshold].sort_values("abs_corr", ascending=False).reset_index(drop=True)


def vif_table(train: pd.DataFrame, cols=None, sample=50_000):
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.tools.tools import add_constant
    if cols is None:
        cols = ["AMT_CREDIT", "AMT_GOODS_PRICE", "AMT_ANNUITY", "AMT_INCOME_TOTAL", "CNT_CHILDREN",
                "CNT_FAM_MEMBERS", "AGE_YEARS", "YEARS_EMPLOYED", "EXT_SOURCE_2", "EXT_SOURCE_3",
                "REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY", "OBS_30_CNT_SOCIAL_CIRCLE",
                "OBS_60_CNT_SOCIAL_CIRCLE", "YEARS_ID_PUBLISH", "YEARS_REGISTRATION"]
    d = train[cols].sample(min(sample, len(train)), random_state=config.RANDOM_STATE)
    d = d.fillna(d.median())
    X = add_constant(d.values)
    v = [variance_inflation_factor(X, i + 1) for i in range(len(cols))]
    out = pd.DataFrame({"feature": cols, "VIF": np.round(v, 2)}).sort_values("VIF", ascending=False)
    out["verdict"] = np.where(out.VIF > 10, "Severe (>10)", np.where(out.VIF > 5, "Moderate (5-10)", "OK (<5)"))
    return out.reset_index(drop=True)


def missing_plot(tax: pd.DataFrame, top=80):
    d = tax.head(top)
    colors = {"Structural": "#8172B3", "MAR": "#DD8452", "MCAR": "#55A868"}
    fig, ax = plt.subplots(figsize=(10, 0.2 * len(d) + 2))
    ax.barh(d["column"], d["missing_%"], color=[colors[t] for t in d["type"]])
    ax.axvline(100 * config.MISSING_DROP_THRESHOLD, color="black", ls="--")
    ax.text(100 * config.MISSING_DROP_THRESHOLD + 0.5, -1, "drop threshold 60%", fontsize=9, va="bottom")
    ax.invert_yaxis()
    ax.set_xlabel("Missing (%) - training split")
    ax.set_title(f"All {len(d)} columns with missing values, coloured by missingness type")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=v, label=k) for k, v in colors.items()], loc="lower right")
    ax.tick_params(axis="y", labelsize=8)
    _save(fig, "00_missing_values.png")


def outlier_boxplots(raw: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
    for ax, c in zip(axes, ["AMT_INCOME_TOTAL", "AMT_CREDIT"]):
        s = raw[c]
        ax.boxplot(s, vert=False, whis=1.5, flierprops=dict(markersize=2, alpha=0.3))
        ax.set_xscale("log")
        ax.axvline(s.quantile(0.99), color=C1, ls="--", label="99th pct (cap)")
        ax.set_title(f"{c} (log x-axis), max={s.max():,.0f}")
        ax.legend()
    fig.tight_layout()
    _save(fig, "00b_outlier_boxplots.png")
