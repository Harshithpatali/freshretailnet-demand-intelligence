# FreshRetailNet Demand Intelligence

An end-to-end retail forecasting and inventory analytics project built with FreshRetailNet-50K, LightGBM, FastAPI, Streamlit and Cloudflare R2.

[![Quality checks](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/workflows/app-quality.yml/badge.svg)](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/workflows/app-quality.yml)

**[Live dashboard](https://freshretailnet-demand-intelligence-v1.streamlit.app/) · [GitHub repository](https://github.com/Harshithpatali/freshretailnet-demand-intelligence)**

## Overview

The project turns retail sales history into forecasts and inventory decision-support analyses. It includes data ingestion, leakage-aware feature engineering, point and quantile forecasting, benchmark evaluation, stockout diagnostics, inventory simulations and a dashboard backed by a read-only API.

> **Target definition:** the model predicts observed daily sales (`sale_amount`), not necessarily unconstrained customer demand. Stockouts can suppress observed sales, so low sales during an out-of-stock period must not automatically be interpreted as low demand.

## Results

### One-day-ahead point forecast

Evaluated on the 350,000-row FreshRetailNet-50K evaluation partition (26 June–2 July 2024), against a seasonal-naive lag-7 baseline:

| Metric | LightGBM | Seasonal naive |
|---|---:|---:|
| WAPE | **32.42%** | 41.83% |
| MAE | **0.38682** | 0.49907 |
| RMSE | **0.67889** | 0.83582 |
| Bias | -5.40% | — |

LightGBM reduced WAPE by approximately **22.49% relative to the baseline**. The model still under-forecasts in aggregate, as reflected by its negative bias.

### Important evaluation caveats

- The calibrated P10–P90 interval achieved **77.46%** coverage on the held-out evaluation period, below its 80% nominal target.
- The calibrated P90 inventory policy achieved a higher observed-sales fill rate than the seasonal-naive policy in the reported simulation, but its simulated total cost was higher under the stated assumptions.
- Inventory costs, service levels and stockout analyses are scenario-based or descriptive. They are not measured business savings or causal lost-sales estimates.
- Multi-horizon experiments and external FreshRetailNet-LT research use separate evaluation designs and populations; their metrics must not be compared directly with the production one-day-ahead benchmark.

Detailed methods, experiment results and limitations are documented in [docs/results/](docs/results/) and [docs/ADVANCED_INVENTORY_AND_FORECAST_RESEARCH.md](docs/ADVANCED_INVENTORY_AND_FORECAST_RESEARCH.md).

## What is included

- **Data pipeline:** checksum-verified source downloads and private Cloudflare R2 storage.
- **Feature engineering:** chronological lag and rolling-history features designed to avoid using contemporaneous sales or stock observations as predictors.
- **Forecasting:** LightGBM point forecasts and P10/P50/P90 quantile models.
- **Evaluation:** seasonal-naive benchmark, MAE, RMSE, WAPE, bias, pinball loss and interval coverage.
- **Inventory analysis:** stockout diagnostics, policy simulations and a service-level constrained replenishment optimizer.
- **Research experiments:** rolling demand-segment backtests, wavelet and forecast-research comparisons, monitoring and demand-censoring sensitivity.
- **Application:** FastAPI serves published artifacts; Streamlit presents the analysis and decision-support views.

## Architecture

```mermaid
flowchart LR
    A[FreshRetailNet-50K] --> B[GitHub Actions ingestion]
    B --> C[(Private Cloudflare R2)]
    C --> D[Feature and model workflows]
    D --> E[(Models, predictions and reports in R2)]
    E --> F[FastAPI read-only API]
    F --> G[Streamlit dashboard]
    D --> H[Backtests and research experiments]
    H --> E
```

## Repository structure

The existing project structure is retained. Main entry points:

| Path | Purpose |
|---|---|
| `api/main.py` | FastAPI artifact API |
| `dashboard/app.py` | Streamlit application |
| `dashboard/presentation.py` | Dashboard presentation helpers |
| `src/train_model.py` | Point-forecast training |
| `src/train_quantile_models.py` | Quantile forecasting and interval calibration |
| `src/simulate_inventory.py` | Inventory policy simulation |
| `src/inventory_optimizer.py` | Store-level replenishment optimization |
| `scripts/` | Ingestion, EDA, diagnostics, reporting and backtest scripts |
| `experiments/` | Demand segmentation, wavelet and forecast research |
| `docs/` | Setup, deployment, methodology and experiment reports |
| `tests/` | Offline regression and data-contract tests |
| `.github/workflows/` | Reproducible workflows and CI quality checks |

## Data and reproducibility

**Source:** [Dingdong-Inc/FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) (CC BY 4.0).

Raw Parquet files are not stored in this repository. They are downloaded, checksum-verified and uploaded to a **private Cloudflare R2 bucket**. The expected object keys are:

```text
raw/train.parquet
raw/eval.parquet
```

To reproduce the full data-backed workflows:

1. Configure `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` and `R2_BUCKET` as GitHub Actions secrets.
2. Follow [docs/DATA_INGESTION.md](docs/DATA_INGESTION.md) and run the ingestion workflow.
3. Run the relevant model, EDA or experiment workflow from the repository's **Actions** tab.
4. Configure the same R2 credentials in the API service to serve the published artifacts.

The point and quantile pipelines reserve the latest 14 distinct training dates for validation and evaluate on the separate evaluation partition. Lagged features use prior observations; contemporaneous hourly sales and current-day stock observations are excluded from model predictors. See the training scripts and [validation documentation](docs/VALIDATION_AND_MONITORING.md) for implementation details.

## Run locally

The complete data-backed application requires the private R2 objects and credentials. A synthetic inventory demo is available without the full dataset or R2 access.

### 1. Install dependencies

Use Python 3.11 (the CI-tested version).

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r api/requirements.txt -r dashboard/requirements.txt
```

### 2. Start the API

```bash
cd api
export R2_ACCOUNT_ID="..."
export R2_ACCESS_KEY_ID="..."
export R2_SECRET_ACCESS_KEY="..."
export R2_BUCKET="..."
uvicorn main:app --reload
```

API documentation: [http://localhost:8000/docs](http://localhost:8000/docs)

### 3. Start the dashboard

In a second terminal:

```bash
cd dashboard
export API_BASE_URL="http://localhost:8000"
streamlit run app.py
```

On Windows PowerShell, use `$env:NAME="value"` to set environment variables.

### 4. Run the synthetic demo

From the repository root:

```bash
python scripts/run_small_demo.py --output-dir demo_output
```

This writes synthetic forecast, inventory simulation and summary outputs. These demonstrate the workflow only; they are not benchmark results.

## Tests and quality checks

From the repository root, install the test and analysis dependencies used by CI, then run:

```bash
python -m compileall -q api dashboard src scripts experiments tests
pytest -q tests
```

GitHub Actions also runs Ruff static checks. The automated tests are offline and mock R2 access; they do not validate live credentials or the availability of remote artifacts.

## Deployment

- **FastAPI:** deploy using the root [render.yaml](render.yaml). Configure the four R2 credentials and `GROQ_API_KEY` in the API service environment. Groq is used only for optional stakeholder brief generation.
- **Streamlit:** deploy `dashboard/app.py` to Streamlit Community Cloud and set `API_BASE_URL` to the deployed API URL.
- Keep R2 and Groq credentials on the server side. Never expose them in dashboard code or commit them to Git.

See [docs/APP_DEPLOYMENT.md](docs/APP_DEPLOYMENT.md) for deployment details. Render's free service may sleep when idle, so its first request after inactivity can be delayed.

## Documentation

- [Data ingestion and R2 setup](docs/DATA_INGESTION.md)
- [R2 processing](docs/R2_PROCESSING.md)
- [Deployment](docs/APP_DEPLOYMENT.md)
- [Validation and monitoring](docs/VALIDATION_AND_MONITORING.md)
- [Advanced inventory and forecast research](docs/ADVANCED_INVENTORY_AND_FORECAST_RESEARCH.md)
- [Later holdout readiness](docs/LATER_HOLDOUT_READINESS.md)
- [Small-data demo](docs/SMALL_DATA_DEMO.md)
- [Experiment results](docs/results/)

## Limitations and next validation steps

1. Score frozen models on a later, untouched time period before considering production promotion.
2. Investigate stockout-censored demand with a validated reconstruction method; do not treat descriptive stockout patterns as lost-sales estimates.
3. Improve and monitor quantile interval coverage across time and stockout-exposure segments.
4. Confirm that every feature is available at the actual forecast issuance time.
5. Validate inventory policies under realistic lead times, replenishment constraints and multiple cost assumptions.
6. Version future reports with the code commit, data snapshot, evaluation dates and configuration.

## Attribution

The FreshRetailNet-50K dataset is distributed under **CC BY 4.0**. Retain attribution to the dataset authors when redistributing or publishing derived work, and consult the [dataset card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) for its terms.

The repository's code license has not been specified. Do not assume the source code is licensed for reuse.
