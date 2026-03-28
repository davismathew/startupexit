# Startup Exit Model

An end-to-end ML system for predicting startup exit scenarios after Series A. Given a company's current metrics, it produces exit type probabilities, time-to-exit distributions, exit value ranges, and investor payoff scenarios via Monte Carlo simulation.

---

## What it predicts

For each startup, the system produces three outputs:

### A. Exit type probabilities
- Acquisition (M&A)
- IPO
- Failure / write-off
- Still private / no exit within horizon

### B. Time-to-exit
- Probability of exit within 12, 24, 36, 60 months
- Median expected time to exit

### C. Exit value distribution
- Not a single number — a range across scenarios
- bear / base / bull expressed as p10 / p50 / p90

These are combined into investor-level payoff scenarios:

```
Investor Payoff = Ownership at Exit × Exit Equity Value
```

With full cap table waterfall support:

```
Common Payoff = max(Exit Value − Liquidation Stack, 0)
```

---

## Quickstart

### 1. Set up the environment

```bash
git clone https://github.com/davismathew/startupexit.git
cd startupexit

python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Train all models

```bash
python main.py
```

This will:
- Generate 5,000 synthetic startup records
- Train the exit type classifier (LightGBM + isotonic calibration)
- Train p10/p50/p90 exit value models (LightGBM quantile regression)
- Train a Cox proportional hazards survival model
- Save all artifacts to `models/`
- Run a demo scenario for a sample AI/SeriesB startup

### 3. Skip training, run demo only

```bash
python main.py --skip-train
```

### 4. Score a batch of companies from CSV

```bash
python main.py --skip-train --csv data/raw/sample_input.csv
```

### 5. Run as an API

```bash
uvicorn app.api:app --reload
```

Then POST to `http://localhost:8000/predict` — see [API reference](#api-reference) below.

---

## Input features

Every company needs the following columns, whether passed as a dict, CSV row, or API payload.

| Feature | Type | Description |
|---|---|---|
| `sector` | string | `SaaS`, `Fintech`, `HealthTech`, `AI`, `Marketplace`, `Infra` |
| `stage` | string | `SeriesA`, `SeriesB`, `SeriesC+` |
| `geo` | string | `US`, `Europe`, `India`, `MiddleEast` |
| `arr_m` | float | Annual recurring revenue in $M |
| `growth_pct` | float | YoY ARR growth % |
| `gross_margin_pct` | float | Gross margin % |
| `burn_multiple` | float | Net burn / net new ARR |
| `runway_months` | int | Months of runway at current burn |
| `headcount` | int | Total employees |
| `investor_quality` | int | Lead investor tier score, 1–5 |
| `founder_prior_exit` | int | 1 if any founder has a prior exit, else 0 |
| `down_round_flag` | int | 1 if last round was a down/flat round, else 0 |
| `market_multiple` | float | Current sector EV/revenue multiple (public comps) |
| `months_since_last_round` | int | Months elapsed since last funding round |

### CSV batch format

For `--csv` mode, add two extra columns alongside the feature columns:

```
company_name, invested_m, ownership_pct, [... all features ...]
```

See `data/raw/sample_input.csv` for a working example.

---

## ML architecture

The system is a four-model stack, not a single monolithic model. Each layer solves a distinct problem.

### Model A — Exit type classifier

Predicts `P(IPO)`, `P(M&A)`, `P(Fail)`, `P(NoExitYet)`.

- **Algorithm:** LightGBM classifier, wrapped in `CalibratedClassifierCV` with isotonic regression
- **Why calibration matters:** Raw classifier outputs are not true probabilities. Isotonic calibration corrects for over-confidence, especially on minority classes like IPO. Uncalibrated probabilities fed into the Monte Carlo engine would skew payoff distributions.
- **File:** `src/train_exit_classifier.py`

### Model B — Survival model (time-to-exit)

Predicts the hazard rate and survival function `S(t)` — the probability a company has *not* yet exited by time `t`.

- **Algorithm:** Cox proportional hazards (`lifelines`)
- **Why survival modeling:** Many companies in any dataset are *still private* — they have not exited yet. These are right-censored observations. Treating them as failures (exit_value = 0) would bias the model. Cox PH correctly accounts for this by learning from the partial information each censored observation provides.
- **Output:** `P(exit by 12m)`, `P(exit by 24m)`, `P(exit by 36m)`, `P(exit by 60m)`, median time to exit
- **File:** `src/survival.py`

### Model C — Exit value models

Predicts the exit value distribution for companies that reach M&A or IPO.

- **Algorithm:** Four separate LightGBM models — p10, p50, p90 quantile regressors + a mean regressor — all trained on `log(exit_value)` to handle the heavy right tail of venture outcomes
- **Why quantile regression:** A single point estimate hides the range. A $400M median exit with a $100M p10 is a very different investment than one with a $300M p10. The p10/p50/p90 outputs feed directly into the Monte Carlo bear/base/bull framing.
- **File:** `src/train_value_model.py`

### Model D — Monte Carlo scenario engine

The bridge between ML outputs and investment decisions.

For each of 10,000 simulations:
1. Sample exit type from classifier probabilities
2. Sample exit timing from survival function
3. Sample exit value by drawing from the log-normal implied by p10/p50/p90
4. Run the full cap table waterfall
5. Record investor payoff

Outputs:
- MOIC distribution (p10/p50/p90/mean)
- `P(>2x)`, `P(>5x)`, `P(>10x)`
- Probability of total loss
- Exit timing distribution
- **File:** `src/scenario_engine.py`

---

## Cap table waterfall

`src/waterfall.py` implements a full liquidation waterfall supporting:

- **Non-participating preferred** — investor receives the higher of (a) liquidation preference or (b) pro-rata conversion value. Models the standard "convert or take preference" decision.
- **Participating preferred** — investor takes liquidation preference *and* participates pro-rata in residual proceeds.
- **Multiple liquidation preferences** — e.g. 2x preference means investor recovers 2× invested before common gets anything.
- **Participation caps** — participating preferred stops participating once total return hits a cap (e.g. 3x invested).
- **Multiple tranches** — stack Series A, B, C preferences in seniority order.

### Example

```python
from src.waterfall import CapTable, PreferredSeries, CommonHolder, compute_waterfall

cap_table = CapTable(
    preferred=[
        PreferredSeries(
            name="Series A",
            invested_m=5.0,
            ownership_pct=20.0,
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
    common=[CommonHolder(name="founders_employees", ownership_pct=58.0)],
)

# Exit at $50M — preferences eat most of it
print(compute_waterfall(50.0, cap_table))

# Exit at $300M — everyone converts to common, waterfall passes through
print(compute_waterfall(300.0, cap_table))
```

---

## Running a single scenario manually

```python
import sys
sys.path.insert(0, ".")

from src.train_exit_classifier import load_classifier
from src.train_value_model import load_value_models
from src.survival import SurvivalModel
from src.waterfall import CapTable, PreferredSeries, CommonHolder
from src.scenario_engine import ScenarioConfig, run_scenarios, summarise_scenarios
from src.utils import print_summary

clf        = load_classifier()
val_models = load_value_models()
surv       = SurvivalModel.load()

startup = {
    "sector": "SaaS",
    "stage": "SeriesB",
    "geo": "US",
    "arr_m": 12.0,
    "growth_pct": 95.0,
    "gross_margin_pct": 74.0,
    "burn_multiple": 1.8,
    "runway_months": 18,
    "headcount": 100,
    "investor_quality": 4,
    "founder_prior_exit": 0,
    "down_round_flag": 0,
    "market_multiple": 9.0,
    "months_since_last_round": 10,
}

cap_table = CapTable(
    preferred=[
        PreferredSeries("Series B", invested_m=15.0, ownership_pct=20.0, liquidation_multiple=1.0)
    ],
    common=[CommonHolder("founders", ownership_pct=80.0)],
)

sim_df  = run_scenarios(
    startup_features=startup,
    classifier_model=clf,
    value_models=val_models,
    cap_table=cap_table,
    investor_series_name="Series B",
    survival_model=surv,
    config=ScenarioConfig(n_sims=10_000),
)

summary = summarise_scenarios(sim_df, invested_m=15.0)
print_summary(summary)
```

---

## API reference

Start the server:

```bash
uvicorn app.api:app --reload
```

### `GET /health`

Returns model load status.

### `POST /predict`

**Request body:**

```json
{
  "startup": {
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
    "months_since_last_round": 8
  },
  "investor": {
    "series_name": "Series B",
    "invested_m": 20.0,
    "ownership_pct": 22.0,
    "liquidation_multiple": 1.0,
    "participating": false,
    "n_sims": 5000
  },
  "common_pool_pct": 78.0
}
```

**Response:**

```json
{
  "exit_probabilities": { "IPO": 0.53, "M&A": 0.34, "NoExitYet": 0.10, "Fail": 0.03 },
  "exit_value_$M":      { "p10": 450.0, "p50": 720.0, "p90": 1100.0, "mean": 760.0 },
  "investor_payoff_$M": { "p10": 98.0, "p50": 158.0, "p90": 242.0, "mean": 167.0, "prob_total_loss": 0.04 },
  "timing_months":      { "p25": 14.0, "median": 22.0, "p75": 30.0 },
  "moic":               { "p10": 4.9, "p50": 7.9, "p90": 12.1, "mean": 8.4, "prob_gt_2x": 0.96, "prob_gt_5x": 0.88, "prob_gt_10x": 0.29 }
}
```

---

## Project structure

```
startupexit/
│
├── data/
│   ├── raw/
│   │   └── sample_input.csv       # CSV template for batch scoring
│   ├── processed/                 # Reserved for real dataset prep
│   └── synthetic/                 # Auto-generated training data (gitignored)
│
├── src/
│   ├── config.py                  # Feature lists, sector maps, paths
│   ├── data_generation.py         # Synthetic dataset generator
│   ├── features.py                # Preprocessor pipeline + derived features
│   ├── train_exit_classifier.py   # Model A: exit type classifier
│   ├── train_value_model.py       # Model C: p10/p50/p90 value models
│   ├── survival.py                # Model B: Cox PH survival model
│   ├── scenario_engine.py         # Model D: Monte Carlo engine + summariser
│   ├── waterfall.py               # Cap table waterfall logic
│   └── utils.py                   # CSV loader, pretty printer, metadata
│
├── app/
│   └── api.py                     # FastAPI prediction service
│
├── models/                        # Saved model artifacts (gitignored)
│   ├── exit_classifier.pkl
│   ├── value_model_p10.pkl
│   ├── value_model_p50.pkl
│   ├── value_model_p90.pkl
│   ├── value_model_mean.pkl
│   ├── survival_model.pkl
│   └── metadata.json
│
├── main.py                        # CLI runner
├── requirements.txt
└── README.md
```

---

## Using real data

The system is currently trained on synthetic data. To use real data:

1. **Assemble a historical dataset** with one row per company observation. Each row needs all features from the input table above, plus:
   - `exit_type`: `IPO`, `M&A`, `Fail`, or `NoExitYet`
   - `duration_months`: months from observation date to exit (or last known date if still private)
   - `event_observed`: `1` if exited, `0` if still private (right-censored)
   - `exit_value_m`: exit value in $M (0 for Fail/NoExitYet)

2. **Load it instead of the synthetic generator:**

```python
import pandas as pd
from src.train_exit_classifier import train_exit_classifier, save_classifier
from src.train_value_model import train_exit_value_models, save_value_models
from src.survival import train_survival_model

df = pd.read_csv("data/raw/your_real_data.csv")

clf        = train_exit_classifier(df)
val_models = train_exit_value_models(df)
surv       = train_survival_model(df)

save_classifier(clf)
save_value_models(val_models)
surv.save()
```

**Potential data sources:**
- Crunchbase / PitchBook API (company fundamentals + funding rounds)
- Public M&A and IPO filings for exit values
- Carta or similar for cap table data
- Your own portfolio tracking spreadsheets

---

## Derived features

Beyond the raw inputs, `src/features.py` computes:

| Feature | Formula | Signal |
|---|---|---|
| `arr_per_burn` | ARR / burn_multiple | Capital efficiency |
| `growth_adj_burn` | growth_pct / burn_multiple | Growth per dollar burned |
| `distress_flag` | runway < 12 AND burn > 2× | Binary distress indicator |
| `momentum_score` | (growth_pct − 100) / burn_multiple | Net growth quality |
| `implied_value_m` | ARR × market_multiple | Market-implied current value |

---

## Mathematical framing

The full system models the joint distribution:

```
P(E, T, V | X, M)
```

Where:
- `E` = exit type
- `T` = time to exit
- `V` = exit value
- `X` = company features
- `M` = market regime (sector multiple, rates, IPO window)

Investor payoff:

```
Π = waterfall(V, cap_table)
```

Expected investor value:

```
EV = E[Π]  over 10,000 simulations
```

Risk-adjusted view (for portfolio work):

```
Risk-adjusted EV = E[Π] / CVaR(Π)
```

---

## What this system does not yet include

The following are known gaps for real capital allocation use:

| Gap | Impact | How to address |
|---|---|---|
| Synthetic training data | All outputs are illustrative only | Replace with Crunchbase/PitchBook data |
| No macro regime model | `market_multiple` is a static input | Add Hidden Markov Model on sector EV/rev time series |
| No employee option pool dilution | Waterfall slightly overestimates common payoff | Model ESOP dilution in `waterfall.py` |
| No time-varying covariates in survival model | Cox model treats features as fixed at observation | Use `lifelines` time-varying API or DeepSurv |
| No portfolio aggregation layer | Each company scored independently | Add portfolio-level Monte Carlo for fund-level EV |
| No model monitoring | Predictions decay as market regime shifts | Add input drift detection + calibration tracking |

---

## Production design (if building a real product)

### Training pipeline
- Python batch jobs on a schedule (weekly/monthly)
- dbt for feature engineering on top of Postgres/BigQuery
- Prefect or Airflow for orchestration
- MLflow or Weights & Biases for experiment tracking

### Serving
- FastAPI (already implemented in `app/api.py`)
- Model versioning via a model registry
- Docker + Cloud Run or ECS for deployment

### Frontend
- Dashboard with scenario sliders (ownership %, dilution, preference structure)
- Exit waterfall sensitivity chart
- Portfolio view: 20 positions, expected fund-level return distribution

### Monitoring
- Input feature drift alerts (ARR/growth distribution shift)
- Classifier calibration decay (recalibrate quarterly)
- Sector-wise prediction accuracy (some sectors change faster)
