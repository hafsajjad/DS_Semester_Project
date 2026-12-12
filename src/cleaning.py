"""Phase 1 - Data Cleaning.

Two kinds of steps live here:

* Stateless, row-wise fixes (sentinel flag, day conversion, invalid categories).
  They use no statistics from other rows, so they are leak-free and may run before the split.
* Steps that learn something from the data (missing-value drop list, redundant columns,
  percentile caps). These are FIT ON THE TRAINING SPLIT ONLY and then applied to val/test.
  Imputation, Winsorization caps, scaling and encoding are fitted inside the scikit-learn
  pipeline (see preprocessing.py), so they are re-fitted inside every CV fold.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from . import config

DAY_COLS = {
    # original column        -> new positive column
    "DAYS_BIRTH": "AGE_YEARS",
    "DAYS_EMPLOYED": "YEARS_EMPLOYED",
    "DAYS_ID_PUBLISH": "YEARS_ID_PUBLISH",
    "DAYS_REGISTRATION": "YEARS_REGISTRATION",
    "DAYS_LAST_PHONE_CHANGE": "YEARS_LAST_PHONE_CHANGE",
}

BUILDING_SUFFIXES = ("_AVG", "_MODE", "_MEDI")
BUILDING_EXTRA = ["HOUSETYPE_MODE", "WALLSMATERIAL_MODE", "FONDKAPREMONT_MODE",
                  "EMERGENCYSTATE_MODE", "TOTALAREA_MODE"]


# --------------------------------------------------------------------------------------
# 1. Anomaly / encoding fixes (stateless)
# --------------------------------------------------------------------------------------
def fix_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise fixes. Safe to run before the split because no statistics are learned."""
    df = df.copy()

    # (a) DAYS_EMPLOYED sentinel 365243 (= +1000 years) -> flag + NaN
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == config.DAYS_EMPLOYED_SENTINEL).astype(int)
    df.loc[df["DAYS_EMPLOYED_ANOM"] == 1, "DAYS_EMPLOYED"] = np.nan

    # (b) negative day counts -> positive years
    for old, new in DAY_COLS.items():
        df[new] = -df[old] / 365.25
        df.drop(columns=old, inplace=True)

    # (c) invalid / placeholder categories -> NaN (handled later by the imputer)
    df["CODE_GENDER"] = df["CODE_GENDER"].replace("XNA", np.nan)          # 4 rows
    df["NAME_FAMILY_STATUS"] = df["NAME_FAMILY_STATUS"].replace("Unknown", np.nan)  # 2 rows
    # ORGANIZATION_TYPE == 'XNA' is NOT random noise: it is exactly the pensioner/unemployed
    # group (same rows as the DAYS_EMPLOYED sentinel). Keep it as a meaningful category.
    df["ORGANIZATION_TYPE"] = df["ORGANIZATION_TYPE"].replace("XNA", "Not_employed")

    # (d) Outlier flag for the single 117,000,000 income (likely a data-entry error)
    df["INCOME_OUTLIER_FLAG"] = (df["AMT_INCOME_TOTAL"] > 1e7).astype(int)
    return df


def anomaly_report(raw: pd.DataFrame) -> pd.DataFrame:
    """Counts of every anomaly we diagnose, for the report."""
    r = raw
    rows = [
        ("DAYS_EMPLOYED == 365243 (sentinel)", int((r.DAYS_EMPLOYED == 365243).sum()),
         "Flag DAYS_EMPLOYED_ANOM, set NaN"),
        ("CODE_GENDER == 'XNA'", int((r.CODE_GENDER == "XNA").sum()), "Set NaN -> imputed"),
        ("NAME_FAMILY_STATUS == 'Unknown'", int((r.NAME_FAMILY_STATUS == "Unknown").sum()), "Set NaN -> imputed"),
        ("ORGANIZATION_TYPE == 'XNA'", int((r.ORGANIZATION_TYPE == "XNA").sum()),
         "Renamed 'Not_employed' (same rows as sentinel)"),
        ("AMT_INCOME_TOTAL > 10M", int((r.AMT_INCOME_TOTAL > 1e7).sum()), "Flag + Winsorize + log1p"),
        *[(f"{c} < 0 (negative day count)", int((r[c] < 0).sum()), f"Converted to positive {DAY_COLS[c]}")
          for c in DAY_COLS],
        ("OBS_30_CNT_SOCIAL_CIRCLE > 100", int((r.OBS_30_CNT_SOCIAL_CIRCLE > 100).sum()), "Winsorized"),
        ("AMT_REQ_CREDIT_BUREAU_QRT > 50", int((r.AMT_REQ_CREDIT_BUREAU_QRT > 50).sum()), "Winsorized"),
        ("FLAG_MOBIL == 0 (near-constant column)", int((r.FLAG_MOBIL == 0).sum()),
         "Kept; carries ~no information (L1 / trees ignore it)"),
        ("Duplicate SK_ID_CURR", int(r.SK_ID_CURR.duplicated().sum()), "None found"),
        ("Fully duplicated rows", int(r.drop(columns="SK_ID_CURR").duplicated().sum()), "None found"),
    ]
    return pd.DataFrame(rows, columns=["Issue", "Count", "Action"])


def rare_categories(df: pd.DataFrame, min_count: int = 50) -> pd.DataFrame:
    """List categorical levels with fewer than `min_count` rows."""
    out = []
    for c in df.select_dtypes(include="object").columns:
        vc = df[c].value_counts()
        for lvl, n in vc[vc < min_count].items():
            out.append({"column": c, "level": lvl, "count": int(n)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------
# 2. Outliers
# --------------------------------------------------------------------------------------
def outlier_summary(df: pd.DataFrame, cols=("AMT_INCOME_TOTAL", "AMT_CREDIT")) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        hi = q3 + 1.5 * iqr
        rows.append({
            "column": c, "Q1": q1, "Q3": q3, "IQR": iqr, "upper_fence(Q3+1.5IQR)": hi,
            "n_above_fence": int((s > hi).sum()), "pct_above_fence": round(100 * (s > hi).mean(), 2),
            "p99": s.quantile(0.99), "p99.9": s.quantile(0.999), "max": s.max(),
            "skew_raw": round(stats.skew(s), 2), "skew_log1p": round(stats.skew(np.log1p(s)), 2),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 3. Split (BEFORE any fitted transformation)
# --------------------------------------------------------------------------------------
def stratified_split(df: pd.DataFrame):
    """70 / 15 / 15 stratified split on TARGET."""
    train_val, test = train_test_split(df, test_size=config.TEST_SIZE, stratify=df[config.TARGET],
                                       random_state=config.RANDOM_STATE)
    rel_val = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val[config.TARGET],
                                  random_state=config.RANDOM_STATE)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def split_summary(splits: dict) -> pd.DataFrame:
    return pd.DataFrame([{"split": k, "rows": len(v), "default_rate_%": round(100 * v[config.TARGET].mean(), 3)}
                         for k, v in splits.items()])


# --------------------------------------------------------------------------------------
# 4. Missing-value taxonomy (computed on TRAIN only)
# --------------------------------------------------------------------------------------
def _is_building(col):
    return col.endswith(BUILDING_SUFFIXES) or col in BUILDING_EXTRA


def missing_taxonomy(train: pd.DataFrame) -> pd.DataFrame:
    """Classify every column with missing values as Structural, MAR or MCAR.

    * Structural: the value cannot exist for that client (no car -> no car age; pensioner ->
      no employment length; property/building block not recorded for the client's dwelling).
    * MAR vs MCAR: we test whether missingness depends on OBSERVED variables
      (chi-square vs NAME_INCOME_TYPE, Mann-Whitney vs AGE_YEARS). Significant (p<0.001) ->
      MAR. Otherwise MCAR is plausible. (MNAR cannot be proven from observed data.)
    """
    miss = train.isna().mean()
    miss = miss[miss > 0].sort_values(ascending=False)
    rows = []
    for col, rate in miss.items():
        ind = train[col].isna().astype(int)
        # dependence on observed data
        ct = pd.crosstab(ind, train["NAME_INCOME_TYPE"].fillna("NA"))
        p_chi = stats.chi2_contingency(ct)[1] if ct.shape[0] == 2 else 1.0
        a = train.loc[ind == 1, "AGE_YEARS"]
        b = train.loc[ind == 0, "AGE_YEARS"]
        p_age = stats.mannwhitneyu(a, b).pvalue if len(a) > 0 and len(b) > 0 else 1.0
        dr_miss = train.loc[ind == 1, config.TARGET].mean()
        dr_obs = train.loc[ind == 0, config.TARGET].mean()

        if col == "OWN_CAR_AGE":
            mtype, why = "Structural", "Missing <=> FLAG_OWN_CAR == 'N' (client has no car)"
        elif col == "YEARS_EMPLOYED":
            mtype, why = "Structural", "Created from the 365243 sentinel: pensioners / unemployed"
        elif _is_building(col):
            mtype, why = "Structural", "Building/property block not recorded for the dwelling (columns missing together)"
        elif min(p_chi, p_age) < 1e-3:
            mtype, why = "MAR", f"Missingness depends on observed vars (chi2 p={p_chi:.1e}, age p={p_age:.1e})"
        else:
            mtype, why = "MCAR", f"No dependence detected (chi2 p={p_chi:.2f}, age p={p_age:.2f})"

        if rate > config.MISSING_DROP_THRESHOLD:
            action = f"DROP (> {int(config.MISSING_DROP_THRESHOLD*100)}% missing)"
        elif train[col].dtype == object:
            action = "Impute mode/'Missing' + indicator"
        else:
            action = "Impute median + indicator"
        rows.append({"column": col, "missing_%": round(100 * rate, 2), "type": mtype,
                     "default_rate_if_missing_%": round(100 * dr_miss, 2),
                     "default_rate_if_present_%": round(100 * dr_obs, 2),
                     "evidence": why, "action": action})
    return pd.DataFrame(rows)


def columns_to_drop(train: pd.DataFrame, corr_threshold: float = 0.95):
    """Learned on TRAIN only:
    1. columns with missing share > threshold;
    2. redundant building _MODE/_MEDI columns that are near-copies (|r| > 0.95) of their _AVG twin.
    """
    miss = train.isna().mean()
    high_missing = sorted(miss[miss > config.MISSING_DROP_THRESHOLD].index)
    redundant = []
    for c in train.columns:
        if c in high_missing:
            continue
        for suf in ("_MODE", "_MEDI"):
            if c.endswith(suf):
                twin = c[: -len(suf)] + "_AVG"
                if twin in train.columns and twin not in high_missing and pd.api.types.is_numeric_dtype(train[c]):
                    r = train[[c, twin]].corr().iloc[0, 1]
                    if abs(r) > corr_threshold:
                        redundant.append(c)
    return high_missing, sorted(redundant)


def apply_drop(df: pd.DataFrame, cols) -> pd.DataFrame:
    return df.drop(columns=[c for c in cols if c in df.columns])
