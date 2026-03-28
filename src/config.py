from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SYNTHETIC = ROOT / "data" / "synthetic"
MODELS_DIR = ROOT / "models"

RANDOM_SEED = 42

# Feature groups
CATEGORICAL_FEATURES = ["sector", "stage", "geo"]
NUMERIC_FEATURES = [
    "arr_m",
    "growth_pct",
    "gross_margin_pct",
    "burn_multiple",
    "runway_months",
    "headcount",
    "investor_quality",
    "founder_prior_exit",
    "down_round_flag",
    "market_multiple",
    "months_since_last_round",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

EXIT_TYPES = ["Fail", "M&A", "IPO", "NoExitYet"]

# Sectors and their characteristics
SECTORS = ["SaaS", "Fintech", "HealthTech", "AI", "Marketplace", "Infra"]
SECTOR_PROBS = [0.28, 0.18, 0.12, 0.18, 0.12, 0.12]
SECTOR_MULTIPLE_BONUS = {
    "AI": 1.5,
    "SaaS": 1.2,
    "Infra": 1.1,
    "Fintech": 1.0,
    "HealthTech": 0.9,
    "Marketplace": 0.8,
}

STAGES = ["SeriesA", "SeriesB", "SeriesC+"]
STAGE_PROBS = [0.35, 0.40, 0.25]
STAGE_MULTIPLE_BONUS = {
    "SeriesA": 0.8,
    "SeriesB": 1.0,
    "SeriesC+": 1.4,
}

GEOS = ["US", "Europe", "India", "MiddleEast"]
GEO_PROBS = [0.45, 0.20, 0.20, 0.15]
