"""
Monte Carlo scenario engine.

Combines:
  - exit type probabilities  (classifier)
  - exit value quantiles     (value models)
  - survival timing          (survival model, optional)
  - cap table waterfall      (waterfall module)

to produce a full investor payoff distribution.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.train_value_model import predict_exit_value
from src.waterfall import CapTable, CommonHolder, PreferredSeries, compute_waterfall


@dataclass
class ScenarioConfig:
    n_sims: int = 10_000
    value_noise_sigma: float = 0.40   # log-scale noise on sampled exit value
    seed: int = 42


def _sample_exit_type(class_labels: list[str], class_probs: list[float], rng: np.random.Generator) -> str:
    return rng.choice(class_labels, p=class_probs)


def _sample_exit_value(
    features_df: pd.DataFrame,
    value_models: dict,
    exit_type: str,
    rng: np.random.Generator,
    noise_sigma: float,
) -> float:
    """Sample a single exit value by interpolating between p10/p50/p90."""
    preds = predict_exit_value(features_df, value_models, exit_type)

    log_p10 = np.log1p(max(preds["p10"], 0.1))
    log_p50 = np.log1p(max(preds["p50"], 0.1))
    log_p90 = np.log1p(max(preds["p90"], 0.1))

    # Approximate log-normal from the three quantile points
    # Use p50 as mean, derive sigma from spread
    sigma_est = (log_p90 - log_p10) / (2 * 1.28)   # ~1.28σ = p90-p10 spread
    sigma_est = max(sigma_est, 0.10)

    sampled_log = rng.normal(loc=log_p50, scale=sigma_est)
    return float(np.expm1(np.clip(sampled_log, -5, 25)))


def _sample_exit_timing(exit_type: str, rng: np.random.Generator) -> int:
    """Fallback timing draw when survival model is not available."""
    params = {
        "IPO":       (30, 10, 6, 84),
        "M&A":       (24,  8, 6, 84),
        "Fail":      (18,  8, 3, 60),
        "NoExitYet": (54, 12, 12, 96),
    }
    mu, sigma, lo, hi = params.get(exit_type, (48, 12, 6, 96))
    return int(np.clip(rng.normal(mu, sigma), lo, hi))


def run_scenarios(
    startup_features: dict,
    classifier_model,
    value_models: dict,
    cap_table: CapTable,
    investor_series_name: str,
    survival_model=None,
    config: ScenarioConfig = ScenarioConfig(),
) -> pd.DataFrame:
    """
    Run Monte Carlo exit scenarios.

    Parameters
    ----------
    startup_features : dict of raw feature values (pre-encoding)
    classifier_model : fitted exit type classifier Pipeline
    value_models     : dict from train_exit_value_models()
    cap_table        : CapTable with full preferred + common structure
    investor_series_name : which series to track for payoff
    survival_model   : optional fitted SurvivalModel (from survival.py)
    config           : ScenarioConfig

    Returns
    -------
    DataFrame with one row per simulation.
    """
    rng = np.random.default_rng(config.seed)
    base_df = pd.DataFrame([startup_features])

    class_probs = classifier_model.predict_proba(base_df)[0]
    class_labels = list(classifier_model.classes_)

    # Survival timing if available
    if survival_model is not None:
        try:
            timing_sf = survival_model.predict_survival_at(
                base_df, horizons=[12, 24, 36, 60]
            )
            _survival_probs = timing_sf.iloc[0][[f"P_exit_by_{t}m" for t in [12, 24, 36, 60]]].values
            _use_survival = True
        except Exception:
            _use_survival = False
    else:
        _use_survival = False

    rows = []
    for _ in range(config.n_sims):
        exit_type = _sample_exit_type(class_labels, class_probs, rng)

        if exit_type in ("M&A", "IPO"):
            exit_value = _sample_exit_value(
                base_df, value_models, exit_type, rng, config.value_noise_sigma
            )
            payoff = compute_waterfall(exit_value, cap_table).get(investor_series_name, 0.0)
        elif exit_type == "Fail":
            exit_value = 0.0
            payoff = 0.0
        else:
            exit_value = 0.0
            payoff = 0.0

        if _use_survival:
            # Sample timing from survival CDF (multinomial over horizon buckets)
            cum_probs = np.clip(_survival_probs, 0, 1)
            bucket_probs = np.diff(np.insert(cum_probs, 0, 0.0))
            # Add "never" bucket
            never_prob = max(0, 1.0 - cum_probs[-1])
            all_probs = np.append(bucket_probs, never_prob)
            all_probs = all_probs / all_probs.sum()   # renormalise
            bucket = rng.choice(len(all_probs), p=all_probs)
            horizons = [12, 24, 36, 60, 96]
            exit_time = int(rng.integers(
                horizons[max(0, bucket - 1)],
                horizons[min(bucket, len(horizons) - 1)] + 1,
            ))
        else:
            exit_time = _sample_exit_timing(exit_type, rng)

        rows.append({
            "exit_type": exit_type,
            "exit_time_months": exit_time,
            "exit_value_m": exit_value,
            "investor_payoff_m": payoff,
        })

    return pd.DataFrame(rows)


def summarise_scenarios(sim_df: pd.DataFrame, invested_m: float = None) -> dict:
    """Produce a summary dict from the simulation DataFrame."""
    payoff = sim_df["investor_payoff_m"]
    value  = sim_df["exit_value_m"]
    timing = sim_df["exit_time_months"]
    types  = sim_df["exit_type"].value_counts(normalize=True).round(4).to_dict()

    summary = {
        "exit_probabilities": types,
        "exit_value_$M": {
            "p10": round(value.quantile(0.10), 1),
            "p50": round(value.quantile(0.50), 1),
            "p90": round(value.quantile(0.90), 1),
            "mean": round(value.mean(), 1),
        },
        "investor_payoff_$M": {
            "p10": round(payoff.quantile(0.10), 2),
            "p50": round(payoff.quantile(0.50), 2),
            "p90": round(payoff.quantile(0.90), 2),
            "mean": round(payoff.mean(), 2),
            "prob_total_loss": round((payoff == 0).mean(), 3),
        },
        "timing_months": {
            "p25": round(timing.quantile(0.25), 0),
            "median": round(timing.median(), 0),
            "p75": round(timing.quantile(0.75), 0),
        },
    }

    if invested_m is not None and invested_m > 0:
        moic = payoff / invested_m
        summary["moic"] = {
            "p10": round(moic.quantile(0.10), 2),
            "p50": round(moic.quantile(0.50), 2),
            "p90": round(moic.quantile(0.90), 2),
            "mean": round(moic.mean(), 2),
            "prob_gt_2x": round((moic > 2).mean(), 3),
            "prob_gt_5x": round((moic > 5).mean(), 3),
            "prob_gt_10x": round((moic > 10).mean(), 3),
        }

    return summary
