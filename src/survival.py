"""
Model B: Survival analysis for time-to-exit.

Uses lifelines (Cox PH + Weibull AFT) to model:
  - right-censored observations (companies still private = censored)
  - P(exit by month T) for any horizon T
  - expected median time to exit

Required columns in training data:
  - duration_months  : time from observation to exit or last observation
  - event_observed   : 1 = exit happened, 0 = still private (censored)
"""

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    from lifelines import CoxPHFitter, WeibullAFTFitter
    from lifelines.utils import concordance_index
    _LIFELINES_AVAILABLE = True
except ImportError:
    _LIFELINES_AVAILABLE = False

from src.config import MODELS_DIR, NUMERIC_FEATURES, RANDOM_SEED


# Features used in survival model (subset — must be numeric after encoding)
_SURVIVAL_NUMERIC = [
    "arr_m", "growth_pct", "gross_margin_pct", "burn_multiple",
    "runway_months", "investor_quality", "founder_prior_exit",
    "down_round_flag", "market_multiple", "months_since_last_round",
]


def _encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode sector/stage/geo for lifelines (needs numeric-only input)."""
    return pd.get_dummies(df, columns=["sector", "stage", "geo"], drop_first=True)


class SurvivalModel:
    """
    Wraps Cox PH and Weibull AFT fitters with a common interface.

    After fitting, call:
        model.predict_survival_at(df, horizons=[12, 24, 36, 60])
        model.median_survival(df)
    """

    def __init__(self, model_type: str = "cox"):
        if not _LIFELINES_AVAILABLE:
            raise ImportError(
                "lifelines is required for survival analysis. "
                "Run: pip install lifelines"
            )
        assert model_type in ("cox", "weibull"), "model_type must be 'cox' or 'weibull'"
        self.model_type = model_type
        self._fitter = CoxPHFitter(penalizer=0.1) if model_type == "cox" else WeibullAFTFitter()
        self._feature_cols: list[str] = []

    def fit(self, df: pd.DataFrame) -> "SurvivalModel":
        enc = _encode_categoricals(df)
        feature_cols = [c for c in enc.columns if c not in ("duration_months", "event_observed", "company_id", "exit_type", "exit_value_m")]
        self._feature_cols = feature_cols

        train_df = enc[feature_cols + ["duration_months", "event_observed"]].copy()

        self._fitter.fit(
            train_df,
            duration_col="duration_months",
            event_col="event_observed",
            show_progress=False,
        )

        c_idx = concordance_index(
            train_df["duration_months"],
            -self._fitter.predict_partial_hazard(train_df),
            train_df["event_observed"],
        )
        print(f"=== Survival Model ({self.model_type}) ===")
        print(f"C-index (train) = {c_idx:.4f}")
        return self

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        enc = _encode_categoricals(df)
        # Align columns — add missing dummies as 0
        for col in self._feature_cols:
            if col not in enc.columns:
                enc[col] = 0
        return enc[self._feature_cols]

    def predict_survival_at(
        self,
        df: pd.DataFrame,
        horizons: list[int] = [12, 24, 36, 60],
    ) -> pd.DataFrame:
        """
        Returns a DataFrame with P(still-no-exit by horizon T) for each row in df.
        I.e., survival function S(T).

        P(exit by T) = 1 - S(T).
        """
        prep = self._prepare(df)
        sf = self._fitter.predict_survival_function(prep, times=horizons)
        # sf columns = row index, rows = horizons
        result = sf.T.copy()
        result.columns = [f"S_{t}m" for t in horizons]
        for t in horizons:
            result[f"P_exit_by_{t}m"] = 1.0 - result[f"S_{t}m"]
        return result

    def median_survival(self, df: pd.DataFrame) -> pd.Series:
        """Returns median survival time (months) per row."""
        prep = self._prepare(df)
        return self._fitter.predict_median(prep)

    def save(self, name: str = "survival_model.pkl") -> None:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, MODELS_DIR / name)
        print(f"Saved survival model to {MODELS_DIR / name}")

    @staticmethod
    def load(name: str = "survival_model.pkl") -> "SurvivalModel":
        return joblib.load(MODELS_DIR / name)


def train_survival_model(df: pd.DataFrame, model_type: str = "cox") -> SurvivalModel:
    model = SurvivalModel(model_type=model_type)
    model.fit(df)
    return model
