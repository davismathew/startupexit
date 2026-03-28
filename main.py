"""
End-to-end runner: train all models, then run a scenario for one startup.

Usage:
    python main.py                         # train + run demo
    python main.py --csv path/to/file.csv  # batch run from CSV
    python main.py --skip-train            # load saved models, run demo
"""

import argparse
import json
import sys
from pathlib import Path

from src.config import MODELS_DIR
from src.data_generation import generate_synthetic_startup_data
from src.features import add_derived_features
from src.train_exit_classifier import load_classifier, save_classifier, train_exit_classifier
from src.train_value_model import load_value_models, save_value_models, train_exit_value_models
from src.survival import train_survival_model
from src.waterfall import CapTable, CommonHolder, PreferredSeries
from src.scenario_engine import ScenarioConfig, run_scenarios, summarise_scenarios
from src.utils import load_startups_csv, print_summary, save_model_metadata, validate_startup_features


DEMO_STARTUP = {
    "sector": "AI",
    "stage": "SeriesB",
    "geo": "US",
    "arr_m": 18.0,
    "growth_pct": 120.0,
    "gross_margin_pct": 78.0,
    "burn_multiple": 1.5,
    "runway_months": 20,
    "headcount": 140,
    "investor_quality": 4,
    "founder_prior_exit": 1,
    "down_round_flag": 0,
    "market_multiple": 11.0,
    "months_since_last_round": 8,
}

DEMO_CAP_TABLE = CapTable(
    preferred=[
        PreferredSeries(
            name="Series A",
            invested_m=8.0,
            ownership_pct=18.0,
            liquidation_multiple=1.0,
            participating=False,
        ),
        PreferredSeries(
            name="Series B",
            invested_m=20.0,
            ownership_pct=22.0,
            liquidation_multiple=1.0,
            participating=False,
        ),
    ],
    common=[
        CommonHolder(name="founders_employees", ownership_pct=60.0),
    ],
)


def train_all(df=None):
    if df is None:
        print("Generating synthetic training data...")
        df = generate_synthetic_startup_data(n=5000, save=True)

    print(f"\nDataset shape: {df.shape}")
    print("Exit distribution:")
    print(df["exit_type"].value_counts(normalize=True).round(3).to_string())

    print("\n--- Training exit classifier ---")
    clf = train_exit_classifier(df)
    save_classifier(clf)

    print("\n--- Training exit value models ---")
    val_models = train_exit_value_models(df)
    save_value_models(val_models)

    print("\n--- Training survival model ---")
    surv = train_survival_model(df, model_type="cox")
    surv.save()

    save_model_metadata({
        "n_train": len(df),
        "classifier": "LightGBM (calibrated)",
        "value_models": "LightGBM quantile p10/p50/p90 + mean",
        "survival": "Cox PH",
    })

    return clf, val_models, surv


def run_demo(clf, val_models, surv, startup: dict = None, cap_table: CapTable = None):
    startup = startup or DEMO_STARTUP
    cap_table = cap_table or DEMO_CAP_TABLE

    missing = validate_startup_features(startup)
    if missing:
        print(f"Warning: missing features {missing}")

    print("\n--- Running 10,000 exit scenarios ---")
    cfg = ScenarioConfig(n_sims=10_000)
    sim_df = run_scenarios(
        startup_features=startup,
        classifier_model=clf,
        value_models=val_models,
        cap_table=cap_table,
        investor_series_name="Series B",
        survival_model=surv,
        config=cfg,
    )

    summary = summarise_scenarios(sim_df, invested_m=20.0)
    print_summary(summary, title="Series B Investor — 10k Exit Scenarios")
    return summary


def run_batch_csv(path: str, clf, val_models, surv):
    companies = load_startups_csv(path)
    print(f"\nBatch run: {len(companies)} companies from {path}\n")

    for company in companies:
        name = company.pop("company_name", company.get("company_id", "unknown"))
        cap_table = CapTable(
            preferred=[
                PreferredSeries(
                    name="Investor",
                    invested_m=float(company.pop("invested_m", 5.0)),
                    ownership_pct=float(company.pop("ownership_pct", 15.0)),
                    liquidation_multiple=1.0,
                )
            ],
            common=[CommonHolder(name="founders", ownership_pct=85.0)],
        )

        cfg = ScenarioConfig(n_sims=5_000)
        sim_df = run_scenarios(
            startup_features=company,
            classifier_model=clf,
            value_models=val_models,
            cap_table=cap_table,
            investor_series_name="Investor",
            survival_model=surv,
            config=cfg,
        )
        summary = summarise_scenarios(sim_df, invested_m=5.0)
        print_summary(summary, title=f"Company: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-train", action="store_true", help="Load saved models instead of retraining")
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV for batch scoring")
    args = parser.parse_args()

    if args.skip_train:
        print("Loading saved models...")
        clf = load_classifier()
        val_models = load_value_models()
        try:
            from src.survival import SurvivalModel
            surv = SurvivalModel.load()
        except Exception:
            surv = None
            print("No saved survival model found — timing will use fallback distributions.")
    else:
        clf, val_models, surv = train_all()

    if args.csv:
        run_batch_csv(args.csv, clf, val_models, surv)
    else:
        run_demo(clf, val_models, surv)


if __name__ == "__main__":
    main()
