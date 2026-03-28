"""
FastAPI prediction service.

Start with:
    uvicorn app.api:app --reload

POST /predict  — run scenario engine for one startup
POST /batch    — run for a list of startups (from JSON)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.train_exit_classifier import load_classifier
from src.train_value_model import load_value_models
from src.survival import SurvivalModel
from src.waterfall import CapTable, CommonHolder, PreferredSeries
from src.scenario_engine import ScenarioConfig, run_scenarios, summarise_scenarios

app = FastAPI(title="Startup Exit Model", version="2.0")


# Load models at startup
try:
    _classifier = load_classifier()
    _value_models = load_value_models()
    try:
        _survival = SurvivalModel.load()
    except Exception:
        _survival = None
    _models_loaded = True
except Exception as e:
    _models_loaded = False
    _load_error = str(e)


class StartupFeatures(BaseModel):
    sector: str
    stage: str
    geo: str
    arr_m: float
    growth_pct: float
    gross_margin_pct: float
    burn_multiple: float
    runway_months: int
    headcount: int
    investor_quality: int = Field(ge=1, le=5)
    founder_prior_exit: int = Field(ge=0, le=1)
    down_round_flag: int = Field(ge=0, le=1)
    market_multiple: float
    months_since_last_round: int


class InvestorInput(BaseModel):
    series_name: str = "Series A"
    invested_m: float = 5.0
    ownership_pct: float = Field(gt=0, le=100, description="% ownership")
    liquidation_multiple: float = 1.0
    participating: bool = False
    n_sims: int = Field(default=5000, ge=100, le=50000)


class PredictRequest(BaseModel):
    startup: StartupFeatures
    investor: InvestorInput
    common_pool_pct: float = Field(
        default=75.0,
        description="% of cap table held by founders + employees",
    )


@app.get("/health")
def health():
    if not _models_loaded:
        raise HTTPException(status_code=503, detail=f"Models not loaded: {_load_error}")
    return {"status": "ok", "survival_model": _survival is not None}


@app.post("/predict")
def predict(req: PredictRequest):
    if not _models_loaded:
        raise HTTPException(status_code=503, detail="Models not loaded. Run training first.")

    features = req.startup.model_dump()
    inv = req.investor

    cap_table = CapTable(
        preferred=[
            PreferredSeries(
                name=inv.series_name,
                invested_m=inv.invested_m,
                ownership_pct=inv.ownership_pct,
                liquidation_multiple=inv.liquidation_multiple,
                participating=inv.participating,
            )
        ],
        common=[
            CommonHolder(
                name="founders_employees",
                ownership_pct=req.common_pool_pct,
            )
        ],
    )

    cfg = ScenarioConfig(n_sims=inv.n_sims)

    sim_df = run_scenarios(
        startup_features=features,
        classifier_model=_classifier,
        value_models=_value_models,
        cap_table=cap_table,
        investor_series_name=inv.series_name,
        survival_model=_survival,
        config=cfg,
    )

    summary = summarise_scenarios(sim_df, invested_m=inv.invested_m)
    return summary
