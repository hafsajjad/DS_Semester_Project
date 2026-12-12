"""Phase 3a - Domain feature engineering.

All features are ROW-WISE ratios/aggregations of a single applicant's own values, so they
use no information from other rows and cannot leak target or test information.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config

ENGINEERED = {
    "CREDIT_INCOME_RATIO": "Loan size relative to yearly income - leverage / affordability.",
    "ANNUITY_INCOME_RATIO": "Share of income spent on the yearly loan payment (debt-service ratio).",
    "CREDIT_TERM": "Annuity / credit = repayment speed; inverse is the loan length in years.",
    "CREDIT_GOODS_RATIO": "Credit / goods price > 1 means the loan finances more than the goods (fees, insurance, cash).",
    "EMPLOYED_AGE_RATIO": "Share of adult life spent in current job - job stability.",
    "INCOME_PER_PERSON": "Income divided by family size - disposable income per head.",
    "ANNUITY_PER_PERSON": "Yearly payment divided by family size.",
    "EXT_SOURCE_MEAN": "Average of the three external credit scores (most predictive group).",
    "EXT_SOURCE_MIN": "Worst of the available external scores.",
    "EXT_SOURCE_STD": "Disagreement between external scores.",
    "EXT_SOURCE_COUNT": "How many external scores exist (thin-file indicator).",
    "DOCUMENT_COUNT": "Number of documents provided (sum of FLAG_DOCUMENT_*).",
    "BUREAU_ENQUIRIES_TOTAL": "Total credit-bureau enquiries across all windows - credit hunger.",
    "SOCIAL_DEFAULT_RATIO_30": "Share of the social circle that defaulted (DEF_30 / OBS_30).",
    "CONTACT_FLAGS_COUNT": "Number of contact channels provided (phones, email).",
}


def _safe_div(a, b):
    b = b.replace(0, np.nan)
    return a / b


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["CREDIT_INCOME_RATIO"] = _safe_div(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_INCOME_RATIO"] = _safe_div(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
    df["CREDIT_TERM"] = _safe_div(df["AMT_ANNUITY"], df["AMT_CREDIT"])
    df["CREDIT_GOODS_RATIO"] = _safe_div(df["AMT_CREDIT"], df["AMT_GOODS_PRICE"])
    df["EMPLOYED_AGE_RATIO"] = _safe_div(df["YEARS_EMPLOYED"], df["AGE_YEARS"])
    df["INCOME_PER_PERSON"] = _safe_div(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])
    df["ANNUITY_PER_PERSON"] = _safe_div(df["AMT_ANNUITY"], df["CNT_FAM_MEMBERS"])

    ext = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in df.columns]
    df["EXT_SOURCE_MEAN"] = df[ext].mean(axis=1)
    df["EXT_SOURCE_MIN"] = df[ext].min(axis=1)
    df["EXT_SOURCE_STD"] = df[ext].std(axis=1)
    df["EXT_SOURCE_COUNT"] = df[ext].notna().sum(axis=1)

    docs = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    df["DOCUMENT_COUNT"] = df[docs].sum(axis=1)

    req = [c for c in df.columns if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
    df["BUREAU_ENQUIRIES_TOTAL"] = df[req].sum(axis=1, min_count=1)

    df["SOCIAL_DEFAULT_RATIO_30"] = _safe_div(df["DEF_30_CNT_SOCIAL_CIRCLE"], df["OBS_30_CNT_SOCIAL_CIRCLE"])

    contact = [c for c in ("FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE",
                           "FLAG_PHONE", "FLAG_EMAIL") if c in df.columns]
    df["CONTACT_FLAGS_COUNT"] = df[contact].sum(axis=1)
    return df


def feature_value_table(train: pd.DataFrame) -> pd.DataFrame:
    """Justify each engineered feature with its univariate ROC-AUC on the TRAIN split.

    AUC is direction-free here: we report max(AUC, 1-AUC) so 0.5 = useless, higher = useful.
    Default rate in the lowest vs highest quintile shows the direction of the effect.
    """
    rows = []
    y = train[config.TARGET]
    for f, why in ENGINEERED.items():
        x = train[f]
        m = x.notna()
        auc = roc_auc_score(y[m], x[m])
        q = pd.qcut(x.rank(method="first"), 5, labels=False)
        dr = train.groupby(q)[config.TARGET].mean()
        rows.append({"feature": f, "univariate_AUC": round(max(auc, 1 - auc), 4),
                     "default_%_Q1(low)": round(100 * dr.iloc[0], 2),
                     "default_%_Q5(high)": round(100 * dr.iloc[-1], 2),
                     "missing_%": round(100 * (~m).mean(), 2), "rationale": why})
    return pd.DataFrame(rows).sort_values("univariate_AUC", ascending=False).reset_index(drop=True)
