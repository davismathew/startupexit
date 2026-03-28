"""
Model C: Exit value regression.

Predicts the exit value distribution for companies that reach M&A or IPO.
Uses quantile regression to produce p10/p50/p90 estimates.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import lightgbm as lgb

from src.config import ALL_FEATURES, CATEGORICAL_FEATURES, MODELS_DIR, NUMERIC_FEATURES, RANDOM_SEED
from src.features import build_preprocessor


# Features for the value model include exit_type as an input
_VALUE_FEATURES = ALL_FEATURES + ["exit_type"]
_VALUE_CAT = CATEGORICAL_FEATURES + ["exit_type"]
_VALUE_NUM = NUMERIC_FEATURES


def _make_quantile_pipe(alpha: float) -> Pipeline:
    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    return Pipeline([
        ("prep", build_preprocessor(_VALUE_CAT, _VALUE_NUM)),
        ("model", model),
    ])


def train_exit_value_models(df: pd.DataFrame) -> dict[str, Pipeline]:
    """
    Train three quantile models (p10 / p50 / p90) and a mean model.

    Returns a dict with keys: 'p10', 'p50', 'p90', 'mean'.
    """
    exited = df[df["exit_type"].isin(["M&A", "IPO"])].copy()

    X = exited[_VALUE_FEATURES]
    y = np.log1p(exited["exit_value_m"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    models: dict[str, Pipeline] = {}

    for label, alpha in [("p10", 0.10), ("p50", 0.50), ("p90", 0.90)]:
        pipe = _make_quantile_pipe(alpha)
        pipe.fit(X_train, y_train)
        models[label] = pipe

    # Mean model (standard regression)
    mean_pipe = Pipeline([
        ("prep", build_preprocessor(_VALUE_CAT, _VALUE_NUM)),
        ("model", lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=8,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            verbose=-1,
        )),
    ])
    mean_pipe.fit(X_train, y_train)
    models["mean"] = mean_pipe

    # Evaluation
    preds_mean = np.expm1(models["mean"].predict(X_test))
    actuals = np.expm1(y_test)
    mae = mean_absolute_error(actuals, preds_mean)
    mape = mean_absolute_percentage_error(actuals, preds_mean)
    print(f"=== Exit Value Model (mean) ===")
    print(f"MAE  = ${mae:.1f}M")
    print(f"MAPE = {mape:.1%}")

    return models


def predict_exit_value(
    features_df: pd.DataFrame,
    models: dict[str, Pipeline],
    exit_type: str,
) -> dict[str, float]:
    """
    Return p10/p50/p90/mean exit value predictions in $M for a given exit_type.
    """
    row = features_df.copy()
    row["exit_type"] = exit_type

    result = {}
    for key, model in models.items():
        log_pred = model.predict(row)[0]
        # Clamp log-scale prediction before expm1 to avoid overflow
        log_pred = float(np.clip(log_pred, -10, 20))
        result[key] = float(np.expm1(log_pred))
    return result


def save_value_models(models: dict[str, Pipeline], prefix: str = "value_model") -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for key, model in models.items():
        path = MODELS_DIR / f"{prefix}_{key}.pkl"
        joblib.dump(model, path)
    print(f"Saved value models to {MODELS_DIR}")


def load_value_models(prefix: str = "value_model") -> dict[str, Pipeline]:
    keys = ["p10", "p50", "p90", "mean"]
    return {k: joblib.load(MODELS_DIR / f"{prefix}_{k}.pkl") for k in keys}
