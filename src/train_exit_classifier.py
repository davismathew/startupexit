"""
Model A: Exit type classifier.

Predicts P(IPO), P(M&A), P(Fail), P(NoExitYet) for a startup
given its current metrics snapshot.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

import lightgbm as lgb

from src.config import ALL_FEATURES, CATEGORICAL_FEATURES, MODELS_DIR, NUMERIC_FEATURES, RANDOM_SEED
from src.features import build_preprocessor


def train_exit_classifier(df: pd.DataFrame, use_lgbm: bool = True) -> Pipeline:
    """
    Train exit type classifier. Returns a fitted sklearn Pipeline.

    Parameters
    ----------
    df : DataFrame with columns in ALL_FEATURES and 'exit_type'
    use_lgbm : use LightGBM (True) or RandomForest (False)
    """
    X = df[ALL_FEATURES]
    y = df["exit_type"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    base_model = (
        lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            verbose=-1,
        )
        if use_lgbm
        else RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=5,
            random_state=RANDOM_SEED,
        )
    )

    pipe = Pipeline([
        ("prep", build_preprocessor(CATEGORICAL_FEATURES, NUMERIC_FEATURES)),
        ("model", CalibratedClassifierCV(base_model, cv=3, method="isotonic")),
    ])

    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    print("=== Exit Classifier ===")
    print(classification_report(y_test, preds))

    return pipe


def save_classifier(model: Pipeline, name: str = "exit_classifier.pkl") -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / name)
    print(f"Saved classifier to {MODELS_DIR / name}")


def load_classifier(name: str = "exit_classifier.pkl") -> Pipeline:
    return joblib.load(MODELS_DIR / name)
