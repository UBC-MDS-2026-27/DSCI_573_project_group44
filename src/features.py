# src/features.py
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_NUMERIC_FEATURES = [
    "CREDIT_INCOME_RATIO",
    "ANNUITY_INCOME_RATIO",
    "EMPLOYED_TO_AGE_RATIO",
    "EXT_SOURCE_MEAN",
    "EXT_SOURCE_STD",
    "EXT_SOURCE_MIN",
]

ENGINEERED_BINARY_FEATURES = [
    "DAYS_EMPLOYED_ANOM",
]


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific row-wise features for Home Credit Default Risk."""
    X = X.copy()

    # 1. Debt-service burden ratios
    income = X["AMT_INCOME_TOTAL"].replace(0, np.nan)
    X["CREDIT_INCOME_RATIO"] = X["AMT_CREDIT"] / income
    X["ANNUITY_INCOME_RATIO"] = X["AMT_ANNUITY"] / income

    # 2. Employment anomaly flag & ratio
    anom_mask = (
        X["DAYS_EMPLOYED"].isna()
        | (X["DAYS_EMPLOYED"] == 365243)
        | (X["DAYS_EMPLOYED"].abs() > X["DAYS_BIRTH"].abs())
    )
    X["DAYS_EMPLOYED_ANOM"] = anom_mask.astype(int)
    days_employed_clean = X["DAYS_EMPLOYED"].where(~anom_mask, np.nan)
    X["DAYS_EMPLOYED"] = days_employed_clean

    age = X["DAYS_BIRTH"].replace(0, np.nan)
    X["EMPLOYED_TO_AGE_RATIO"] = days_employed_clean / age

    # 3. Cross-bureau external score aggregations
    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    X["EXT_SOURCE_MEAN"] = X[ext_cols].mean(axis=1)
    X["EXT_SOURCE_STD"] = X[ext_cols].std(axis=1)
    X["EXT_SOURCE_MIN"] = X[ext_cols].min(axis=1)

    return X


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer for row-wise Home Credit features."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        return add_features(X)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_
        return np.asarray(
            list(input_features)
            + ENGINEERED_NUMERIC_FEATURES
            + ENGINEERED_BINARY_FEATURES,
            dtype=object,
        )


def make_feature_engineer() -> FeatureEngineer:
    """Return a scikit-learn compatible FeatureEngineer transformer."""
    return FeatureEngineer()