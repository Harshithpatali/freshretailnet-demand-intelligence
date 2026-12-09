# FreshRetailNet Demand Intelligence

**Retail forecasting, uncertainty diagnostics and inventory decision support.**

A deployed data-science application built around the FreshRetailNet-50K retail time series. It combines exploratory analysis, leakage-aware forecasting, probabilistic intervals, stockout diagnostics and replenishment simulations in a Streamlit dashboard backed by a read-only FastAPI service.

<p>
  <a href="https://freshretailnet-demand-intelligence-v1.streamlit.app/"><strong>Open live dashboard →</strong></a> ·
  <a href="https://freshretailnet-demand-intelligence.onrender.com/docs">API documentation</a> ·
  <a href="docs/README.md">Project documentation</a> ·
  <a href="docs/EVIDENCE_STATUS_2026-12-09.md">Evidence and limitations</a>
</p>

[![Quality checks](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/workflows/app-quality.yml/badge.svg)](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/workflows/app-quality.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Forecasting-LightGBM-2C8C45)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Cloudflare R2](https://img.shields.io/badge/Storage-Cloudflare%20R2-F38020?logo=cloudflare&logoColor=white)

---

## At a glance

| | |
|---|---|
| **Problem** | Forecast store–product observed sales and understand the uncertainty and operational trade-offs behind replenishment decisions. |
| **Data** | FreshRetailNet-50K: 4.85M observations, 19 source fields, 898 stores and 50,000 store–product series. |
| **Model** | LightGBM point and quantile forecasts, compared with a seasonal-naive lag-7 baseline. |
| **Application** | Streamlit analytics workspace, FastAPI read-only API and private Cloudflare R2 artifact storage. |
| **Automation** | GitHub Actions for quality checks, ingestion, training, monitoring and reproducible research runs. |

## Dashboard

The deployed workspace includes source-data exploration, feature-level EDA, relationships and hourly patterns, forecast evaluation, stockout diagnostics, probabilistic intervals and inventory decision views.

**[Launch the dashboard](https://freshretailnet-demand-intelligence-v1.streamlit.app/)**

The dashboard currently reports API readiness and R2 reachability in the interface. The API is hosted on a free Render instance and may need to wake after inactivity.

## Forecast results

### Original FreshRetailNet-50K evaluation

The point model was evaluated on the held-out dates **26 June–2 July 2024** (350,000 rows). The benchmark is a seasonal-naive forecast using the value from seven days earlier.

| Metric | LightGBM | Seasonal-naive | Relative change |
|---|---:|---:|---:|
| WAPE | **35.23%** | 41.83% | **15.8% lower** |
| MAE | **0.42037** | 0.49907 | **15.8% lower** |
| RMSE | **0.72131** | 0.83582 | **13.7% lower** |
| Signed bias | +2.11% | +0.28% | — |

The results are from the feature-contract v1 training run [#48277851157](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851157). The explicit forecast-time allowlist uses static identifiers, deterministic calendar fields and lagged historical features; target-day fields without verified forecast-time availability are excluded.

### Uncertainty is measured, not assumed

| Interval result | Held-out coverage |
|---|---:|
| Raw P10–P90 | 73.95% |
| Global split-conformal P10–P90 | 77.28% |
| Nominal target | 80.00% |

Calibration did not reach the nominal 80% target. The most severe stockout-exposure segment (16+ contemporaneous stockout hours) had only **42.89%** interval coverage across 12,541 rows. A validation-fitted 95% sensitivity interval raises this segment to **78.67%** (93.51% overall), but its mean width rises to 1.846 from 1.457 and it still under-covers. Wider intervals are shown as a trade-off, not promoted as a high-stockout service promise. See the [quantile evaluation](docs/results/quantile_evaluation.md) and [monitoring report](docs/results/forecast_monitoring.md).

## Inventory analysis: separate cohort, explicit caveats

Inventory optimizer and later scenario evidence uses the **separate FreshRetailNet-LT population**, not the original FreshRetailNet-50K benchmark above. In the latest rerun, empirical fill was 79.66% for balanced 90%, 60.07% for constrained 90% and 42.48% for tight 95%; every scenario missed its requested target. A five-sample empirical-bootstrap demand challenger did not improve fill in any scenario and was not promoted. These are simulations using observed-sales proxies and illustrative assumptions, not measured retailer outcomes, savings or live service-level guarantees. See the [inventory backtest](docs/results/inventory_optimizer_backtest.md) and [evidence report](docs/EVIDENCE_STATUS_2026-12-09.md) for the comparisons and population boundaries.

## What the project demonstrates

- **Time-series modelling:** chronological validation, lag and rolling-history features, point and quantile LightGBM models.
- **Baseline discipline:** held-out comparisons against a seasonal-naive benchmark.
- **Uncertainty evaluation:** pinball loss, interval width, empirical coverage and subgroup diagnostics.
- **Retail analytics:** data quality, store/product summaries, daily/hourly patterns and stockout-exposure analysis.
- **Decision modelling:** inventory policy simulations with explicit lead-time, review-period, capacity and cost assumptions.
- **Data engineering:** Parquet ingestion, checksum/provenance checks and private object storage in Cloudflare R2.
- **Application engineering:** FastAPI endpoints, Streamlit UI, deployment configuration and GitHub Actions automation.
- **Testing:** offline regression tests, feature-contract checks, Ruff and Python compile checks.

## Architecture

```mermaid
flowchart LR
    A[FreshRetailNet-50K] --> B[GitHub Actions ingestion]
    B --> C[(Private Cloudflare R2)]
    C --> D[Feature engineering and model training]
    D --> E[(Model artifacts and evaluation outputs)]
    E --> F[FastAPI read-only API]
    F --> G[Streamlit dashboard]
    D --> H[Validation and inventory simulations]
    H --> E
```

| Layer | Implementation |
|---|---|
| Data and storage | Hugging Face dataset source, Parquet, Cloudflare R2 |
| Modelling | Python, Pandas, NumPy, LightGBM |
| Evaluation | MAE, RMSE, WAPE, bias, pinball loss, interval coverage |
| Analytics | Plotly, descriptive EDA, stockout diagnostics |
| Serving | FastAPI on Render |
| Frontend | Streamlit Community Cloud |
| Automation and tests | GitHub Actions, pytest, Ruff |

## Run locally

Use Python 3.11. The public repository does not contain the private raw dataset or production artifacts; the full data-backed application needs access to the configured R2 bucket.

### 1. Install application dependencies

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r api/requirements.txt -r dashboard/requirements.txt
```

### 2. Start the API

Set the following environment variables in the shell or deployment secret store. Never commit real values.

```text
R2_ACCOUNT_ID=
R2_ACCESS_KEY_ID=
R2_SECRET_ACCESS_KEY=
R2_BUCKET=
```

```bash
cd api
uvicorn main:app --reload
```

The API docs are available at [http://localhost:8000/docs](http://localhost:8000/docs).

### 3. Start the dashboard

In a second terminal:

```bash
cd dashboard

# macOS / Linux
export API_BASE_URL="http://localhost:8000"

# Windows PowerShell
# $env:API_BASE_URL = "http://localhost:8000"

streamlit run app.py
```

For the exact Render and Streamlit Community Cloud setup, see [APP_DEPLOYMENT.md](docs/APP_DEPLOYMENT.md).

### Run tests

```bash
pip install -r requirements-dev.txt
python -m compileall -q api dashboard src scripts experiments tests
pytest -q tests
```

The CI workflow runs the maintained Ruff target list, Python compilation and offline tests (see [app-quality.yml](.github/workflows/app-quality.yml)). Cloud dependencies are mocked where appropriate, so a passing offline suite does not by itself prove external service availability.

## Repository map

```text
api/             FastAPI service and Render configuration
dashboard/       Streamlit application and decision brief
src/             Forecast training and inventory engines
scripts/         Data ingestion, EDA, diagnostics and validation runners
experiments/     Time-series, segmentation and wavelet research
tests/           Offline regression and data-contract tests
docs/            Setup, methods, evidence and experiment reports
.github/         CI, deployment and reproducible research workflows
```

Start with the [documentation index](docs/README.md). It links to methodology, deployment, reproducibility, validation results and research reports.

## Interpretation and known limitations

1. The target, `sale_amount`, is **globally normalized observed sales**. It is not raw units, revenue, profit or uncensored latent demand. Stockouts can censor observed sales.
2. The descriptive EDA does not identify causal effects of discounts, stockouts or calendar events.
3. The quantile interval is below nominal coverage overall and substantially under-covers the highest stockout-exposure segment.
4. Inventory service-level results are simulated on a separate cohort; requested service targets were not empirically achieved.
5. No later untouched holdout from the original FreshRetailNet-50K population has passed the provenance gate yet.

These constraints are part of the project’s findings, not footnotes to hide. The [evidence status report](docs/EVIDENCE_STATUS_2026-12-09.md) records the current result, source population and completion gate for each major claim.

---

**Author:** [Harshith Devaraja](https://github.com/Harshithpatali) · **Repository:** [GitHub](https://github.com/Harshithpatali/freshretailnet-demand-intelligence)
