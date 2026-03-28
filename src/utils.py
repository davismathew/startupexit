"""
Utility helpers: pretty printing, CSV loading, model metadata.
"""

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import ALL_FEATURES, MODELS_DIR


def print_summary(summary: dict, title: str = "Scenario Summary") -> None:
    """Pretty-print a scenario summary dict."""
    print(f"\n{'=' * 50}")
    print(f"  {title}")
    print(f"{'=' * 50}")

    def _fmt(v):
        if isinstance(v, float):
            return f"{v:,.2f}"
        return str(v)

    def _section(label, d):
        print(f"\n  [{label}]")
        for k, v in d.items():
            print(f"    {k:<30} {_fmt(v)}")

    for section, content in summary.items():
        if isinstance(content, dict):
            _section(section, content)
        else:
            print(f"  {section}: {_fmt(content)}")

    print()


def validate_startup_features(features: dict) -> list[str]:
    """Return a list of missing feature keys."""
    return [f for f in ALL_FEATURES if f not in features]


def load_startups_csv(path: str) -> list[dict]:
    """
    Load a CSV of startup metrics and return a list of feature dicts.

    The CSV should have columns matching ALL_FEATURES.
    Extra columns (e.g. company_name) are preserved as metadata.
    """
    df = pd.read_csv(path)
    missing = [f for f in ALL_FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    return df.to_dict(orient="records")


def save_model_metadata(metadata: dict, name: str = "metadata.json") -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metadata["saved_at"] = datetime.utcnow().isoformat()
    path = MODELS_DIR / name
    with open(path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to {path}")


def load_model_metadata(name: str = "metadata.json") -> dict:
    path = MODELS_DIR / name
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)
