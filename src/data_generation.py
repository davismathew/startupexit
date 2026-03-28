"""
Synthetic startup dataset generator.

Produces a panel of historical startups with known exit outcomes,
suitable for training all three model layers (classifier, value, survival).
"""

import numpy as np
import pandas as pd

from src.config import (
    RANDOM_SEED,
    SECTORS, SECTOR_PROBS, SECTOR_MULTIPLE_BONUS,
    STAGES, STAGE_PROBS, STAGE_MULTIPLE_BONUS,
    GEOS, GEO_PROBS,
    DATA_SYNTHETIC,
)


def generate_synthetic_startup_data(n: int = 4000, save: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    df = pd.DataFrame({
        "company_id": [f"co_{i:05d}" for i in range(n)],
        "sector": rng.choice(SECTORS, n, p=SECTOR_PROBS),
        "stage": rng.choice(STAGES, n, p=STAGE_PROBS),
        "geo": rng.choice(GEOS, n, p=GEO_PROBS),
        "arr_m": np.round(rng.lognormal(mean=2.2, sigma=0.7, size=n), 2),
        "growth_pct": np.round(rng.normal(loc=85, scale=45, size=n), 1),
        "gross_margin_pct": np.round(rng.normal(loc=68, scale=12, size=n), 1),
        "burn_multiple": np.round(rng.lognormal(mean=0.35, sigma=0.5, size=n), 2),
        "runway_months": rng.integers(6, 36, n),
        "headcount": rng.integers(20, 1200, n),
        "investor_quality": rng.integers(1, 6, n),
        "founder_prior_exit": rng.binomial(1, 0.25, n),
        "down_round_flag": rng.binomial(1, 0.12, n),
        "market_multiple": np.round(rng.normal(loc=8.0, scale=3.0, size=n), 2),
        "months_since_last_round": rng.integers(1, 30, n),
    })

    # Clip to plausible ranges
    df["growth_pct"] = df["growth_pct"].clip(-40, 300)
    df["gross_margin_pct"] = df["gross_margin_pct"].clip(10, 95)
    df["market_multiple"] = df["market_multiple"].clip(1.5, 30)

    # Latent quality score drives exit category
    sector_bonus = df["sector"].map({
        "AI": 1.0, "SaaS": 0.6, "Infra": 0.5,
        "Fintech": 0.3, "HealthTech": 0.2, "Marketplace": 0.1,
    })
    stage_bonus = df["stage"].map({"SeriesA": 0.1, "SeriesB": 0.4, "SeriesC+": 0.8})

    quality_score = (
        0.08 * df["arr_m"]
        + 0.03 * df["growth_pct"]
        + 0.04 * df["gross_margin_pct"]
        - 1.4  * df["burn_multiple"]
        + 0.05 * df["runway_months"]
        + 0.60 * df["investor_quality"]
        + 0.80 * df["founder_prior_exit"]
        - 1.20 * df["down_round_flag"]
        + 0.22 * df["market_multiple"]
        - 0.04 * df["months_since_last_round"]
        + sector_bonus
        + stage_bonus
        + rng.normal(0, 2.0, n)
    )

    def _exit_type(s: float) -> str:
        if s < 4:
            return "Fail"
        if s < 8:
            return "NoExitYet"
        if s < 12:
            return "M&A"
        return "IPO"

    df["exit_type"] = quality_score.map(_exit_type)

    # Survival columns: duration + event indicator (right-censored for NoExitYet)
    df["event_observed"] = (df["exit_type"] != "NoExitYet").astype(int)

    exit_times = []
    for row in df.itertuples(index=False):
        modifier = (
            -0.12 * row.growth_pct
            - 0.80 * row.investor_quality
            - 1.10 * row.founder_prior_exit
            + 2.80 * row.burn_multiple
            - 0.40 * row.market_multiple
            + 4.00 * row.down_round_flag
        )
        t = 48 + modifier + rng.normal(0, 8)
        if row.exit_type == "IPO":
            t -= 10
        elif row.exit_type == "M&A":
            t -= 4
        elif row.exit_type == "Fail":
            t -= 12
        else:
            t += 10
        exit_times.append(int(np.clip(round(t), 6, 84)))

    df["duration_months"] = exit_times

    # Exit value — only meaningful for M&A / IPO
    exit_values = []
    for row in df.itertuples(index=False):
        if row.exit_type in ("M&A", "IPO"):
            sec_adj = SECTOR_MULTIPLE_BONUS.get(row.sector, 1.0)
            stg_adj = STAGE_MULTIPLE_BONUS.get(row.stage, 1.0)
            rev_mult = max(
                1.0,
                row.market_multiple * sec_adj * stg_adj * rng.normal(1.0, 0.2),
            )
            val = row.arr_m * rev_mult * (1 + max(row.growth_pct, 0) / 250)
            if row.exit_type == "IPO":
                val *= rng.uniform(1.8, 3.5)
            else:
                val *= rng.uniform(0.9, 1.8)
            exit_values.append(round(max(10.0, val), 2))
        else:
            exit_values.append(0.0)

    df["exit_value_m"] = exit_values

    if save:
        DATA_SYNTHETIC.mkdir(parents=True, exist_ok=True)
        path = DATA_SYNTHETIC / "startups.csv"
        df.to_csv(path, index=False)
        print(f"Saved synthetic data to {path}")

    return df
