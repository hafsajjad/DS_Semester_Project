"""Phase 3b - Encoding & scaling pipeline (scikit-learn ColumnTransformer).

Everything that LEARNS from data (medians, percentile caps, category levels, target means,
scaler centres) is a transformer inside this pipeline. Because the whole pipeline is passed
to cross_validate / fit, every statistic is re-learned inside each training fold only:
no information from validation folds, the validation split or the test split leaks in.

Branches
--------
amount   : median impute (+indicator) -> Winsorize 1/99 pct -> log1p -> RobustScaler
numeric  : median impute (+indicator) -> Winsorize 0.5/99.5 pct -> RobustScaler
low-card : mode / 'Missing' impute -> One-Hot (rare levels < 50 rows merged as 'infrequent')
high-card: 'Missing' impute -> in-fold TargetEncoder (5-fold cross-fitting) + FrequencyEncoder
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, TargetEncoder

from . import config


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to percentiles learned on the training data (fold) only.

    Binary / near-constant columns (<= 2 distinct values) are left untouched: clipping a rare
    0/1 flag at the 99th percentile would turn it into a constant and destroy its information.
    """

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        binary = np.array([len(np.unique(X[~np.isnan(X[:, j]), j])) <= 2 for j in range(X.shape[1])])
        self.lo_[binary] = -np.inf
        self.hi_[binary] = np.inf
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None
                          else [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace a category by its relative frequency in the training data (fold)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.cols_ = list(X.columns)
        self.maps_ = [X[c].value_counts(normalize=True).to_dict() for c in X.columns]
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.cols_)
        out = np.column_stack([X[c].map(m).fillna(0.0).astype(float).values
                               for c, m in zip(self.cols_, self.maps_)])
        return out

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else self.cols_
        return np.asarray([f"{c}_freq" for c in names], dtype=object)


def column_groups(X: pd.DataFrame):
    """Split columns into amount / numeric / low-card / high-card groups."""
    feats = [c for c in X.columns if c not in (config.TARGET, config.ID_COL)]
    cat = [c for c in feats if X[c].dtype == object]
    num = [c for c in feats if c not in cat]
    amount = [c for c in config.AMOUNT_COLS if c in num]
    num = [c for c in num if c not in amount]
    high = [c for c in config.HIGH_CARD_COLS if c in cat]
    low = [c for c in cat if c not in high]
    # tiny missingness (< 1 %) -> mode; larger / structural -> explicit 'Missing' level
    low_mode = [c for c in low if X[c].isna().mean() < 0.01]
    low_const = [c for c in low if c not in low_mode]
    return dict(amount=amount, numeric=num, low_mode=low_mode, low_const=low_const, high=high)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    g = column_groups(X)
    amount_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("winsor", Winsorizer(0.01, 0.99)),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", RobustScaler()),
    ])
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("winsor", Winsorizer(0.005, 0.995)),
        ("scale", RobustScaler()),
    ])
    ohe = dict(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False)
    low_mode_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(**ohe)),
    ])
    low_const_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("ohe", OneHotEncoder(**ohe)),
    ])
    high_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encode", FeatureUnion([
            # TargetEncoder.fit_transform uses internal 5-fold cross-fitting => in-fold encoding
            ("target", Pipeline([("te", TargetEncoder(target_type="binary", cv=5,
                                                      random_state=config.RANDOM_STATE)),
                                 ("scale", RobustScaler())])),
            ("freq", Pipeline([("fe", FrequencyEncoder()), ("scale", RobustScaler())])),
        ])),
    ])
    return ColumnTransformer([
        ("amount", amount_pipe, g["amount"]),
        ("num", num_pipe, g["numeric"]),
        ("cat_mode", low_mode_pipe, g["low_mode"]),
        ("cat_missing", low_const_pipe, g["low_const"]),
        ("high_card", high_pipe, g["high"]),
    ], remainder="drop", verbose_feature_names_out=True)
