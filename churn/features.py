"""Cleaning + feature engineering, packaged as an sklearn transformer so the
exact same logic runs at training time and inside the API (no train/serve skew)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET = "churn"
RAW_NUMERIC = [
    "tenure_months", "monthly_charges_inr", "total_charges_inr",
    "support_calls_last_90_days", "late_payments_last_6_months",
]
RAW_CATEGORICAL = [
    "contract_type", "internet_service", "phone_service",
    "tech_support", "streaming_service", "payment_method",
]
RAW_FEATURES = RAW_NUMERIC + RAW_CATEGORICAL

ENGINEERED_NUMERIC = ["avg_monthly_spend", "service_usage_score", "risk_events", "spend_ratio"]
NUM_FEATURES = RAW_NUMERIC + ENGINEERED_NUMERIC
CAT_FEATURES = RAW_CATEGORICAL + ["tenure_group"]

NON_NEGATIVE = ["tenure_months", "monthly_charges_inr", "total_charges_inr"]
INVALID_TOKENS = {"", "unknown", "na", "n/a", "null", "nan"}


def _clean_cat(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    v = str(v).strip()
    return np.nan if v.lower() in INVALID_TOKENS else v


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless cleaning: enforce types, turn invalid values into NaN."""
    df = df.copy()
    for col in RAW_FEATURES:                      # tolerate missing columns (API)
        if col not in df.columns:
            df[col] = np.nan
    for col in RAW_NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in NON_NEGATIVE:                      # negative tenure / charges are invalid
        df.loc[df[col] < 0, col] = np.nan
    for col in RAW_CATEGORICAL:
        df[col] = pd.Series([_clean_cat(v) for v in df[col]], index=df.index, dtype=object)
    # Blank internet_service means no internet plan
    # (199/219 of those rows also have no tech support / streaming).
    df["internet_service"] = df["internet_service"].fillna("No Internet")
    return df[RAW_FEATURES]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """clean -> impute (statistics learned on TRAIN only) -> engineer features."""

    def fit(self, X, y=None):
        X = clean(X)
        self.medians_ = X[RAW_NUMERIC].median().to_dict()
        cats = [c for c in RAW_CATEGORICAL if c != "internet_service"]
        self.modes_ = {c: X[c].mode().iloc[0] for c in cats}
        return self

    def transform(self, X):
        X = clean(X)
        for c in ["tenure_months", "monthly_charges_inr"]:
            X[c] = X[c].fillna(self.medians_[c])
        # total charges ~= tenure * monthly when missing
        X["total_charges_inr"] = X["total_charges_inr"].fillna(
            X["tenure_months"] * X["monthly_charges_inr"])
        for c in ["support_calls_last_90_days", "late_payments_last_6_months"]:
            X[c] = X[c].fillna(self.medians_[c])
        for c, m in self.modes_.items():
            X[c] = X[c].fillna(m)

        # ---- feature engineering ----
        X["tenure_group"] = pd.cut(
            X["tenure_months"], bins=[-1, 12, 24, 48, np.inf],
            labels=["0-12m", "13-24m", "25-48m", "49m+"]).astype(str)
        X["avg_monthly_spend"] = X["total_charges_inr"] / X["tenure_months"].clip(lower=1)
        X["service_usage_score"] = (
            (X["phone_service"] == "Yes").astype(int)
            + (X["tech_support"] == "Yes").astype(int)
            + (X["streaming_service"] == "Yes").astype(int)
            + (X["internet_service"] != "No Internet").astype(int))
        X["risk_events"] = X["support_calls_last_90_days"] + X["late_payments_last_6_months"]
        X["spend_ratio"] = X["avg_monthly_spend"] / X["monthly_charges_inr"].clip(lower=1)
        return X[NUM_FEATURES + CAT_FEATURES]
