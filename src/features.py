"""
Feature engineering and preprocessing pipeline builders.
"""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor(
    categorical_cols: list[str] = CATEGORICAL_FEATURES,
    numeric_cols: list[str] = NUMERIC_FEATURES,
) -> ColumnTransformer:
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer([
        ("cat", cat_pipe, categorical_cols),
        ("num", num_pipe, numeric_cols),
    ], remainder="drop")


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add domain-derived features. These expand the raw columns inplace.
    Call before splitting into train/test.
    """
    df = df.copy()

    # Capital efficiency proxy: ARR per unit of burn
    df["arr_per_burn"] = df["arr_m"] / (df["burn_multiple"].clip(lower=0.01))

    # Growth-adjusted burn: penalise slow-growing companies with high burn
    df["growth_adj_burn"] = df["growth_pct"] / (df["burn_multiple"].clip(lower=0.01))

    # Distress flag: low runway AND high burn
    df["distress_flag"] = (
        (df["runway_months"] < 12) & (df["burn_multiple"] > 2.0)
    ).astype(int)

    # Momentum: growth relative to burn (higher is better)
    df["momentum_score"] = (df["growth_pct"] - 100) / (df["burn_multiple"].clip(lower=0.01))

    # Market regime: ARR * market_multiple gives a rough public-market-implied value
    df["implied_value_m"] = df["arr_m"] * df["market_multiple"]

    return df


def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV of startup metrics and apply derived features."""
    df = pd.read_csv(path)
    df = add_derived_features(df)
    return df
