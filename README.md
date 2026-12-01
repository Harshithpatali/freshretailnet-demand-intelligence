# FreshRetailNet Demand Intelligence

**An end-to-end retail demand forecasting and inventory decision-support system, from raw data to a deployed dashboard.**

[![Quality checks](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/workflows/app-quality.yml/badge.svg)](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/workflows/app-quality.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-forecasting-brightgreen)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B)
![Cloudflare R2](https://img.shields.io/badge/Cloudflare-R2-F38020)

### 👉 **[Live dashboard](https://freshretailnet-demand-intelligence-v1.streamlit.app/)** · [Source code](https://github.com/Harshithpatali/freshretailnet-demand-intelligence)

> The API runs on a free tier and may take a few seconds to wake on the first request.

---

## The problem

Fresh-food retailers have to decide how much stock to order every day. Over-ordering means waste, and under-ordering means empty shelves. This project forecasts daily sales across 50K store–product series and turns those forecasts into inventory recommendations.

## Headline results

One-day-ahead forecast on a held-out evaluation week (26 June–2 July 2024, 350,000 rows), compared with a seasonal-naive baseline:

| Metric | LightGBM | Baseline | Improvement |
|---|---:|---:|---:|
| **WAPE** | **32.42%** | 41.83% | **−22.5% relative** |
| MAE | 0.387 | 0.499 | −22.5% |
| RMSE | 0.679 | 0.836 | −18.8% |

Beyond point forecasts, the project also includes P10/P50/P90 quantile models (77.46% interval coverage against an 80% target), stockout diagnostics, inventory policy simulations and a service-level-constrained replenishment optimizer.

## What I built

- **Data pipeline:** checksum-verified ingestion of the source data into private Cloudflare R2 storage, run through GitHub Actions.
- **Leakage-aware feature engineering:** chronological lag and rolling features that exclude same-day sales and stock signals.
- **Forecasting:** LightGBM point models plus calibrated quantile models for prediction intervals.
- **Evaluation:** seasonal-naive benchmark, MAE, RMSE, WAPE, bias, pinball loss and interval coverage.
- **Inventory analytics:** stockout diagnostics, policy simulations and a replenishment optimizer.
- **Research experiments:** rolling demand-segment backtests, wavelet comparisons, monitoring and demand-censoring sensitivity analysis.
- **Serving layer:** a read-only FastAPI service feeding a Streamlit dashboard, deployed on Render and Streamlit Community Cloud.
- **Engineering quality:** offline regression tests with mocked storage, Ruff linting and CI on every push.

## Skills demonstrated

| Area | Evidence in this repo |
|---|---|
| Machine learning | Gradient-boosted forecasting, quantile regression, interval calibration, benchmarking |
| Time-series rigor | Chronological validation split, leakage prevention, backtesting |
| Data engineering | Checksummed ingestion, object storage (R2), reproducible workflows |
| MLOps / DevOps | GitHub Actions pipelines, CI quality gates, cloud deployment |
| Backend | FastAPI service with typed, documented endpoints |
| Analytics / product | Streamlit decision-support dashboard, inventory cost and service-level tradeoffs |
| Testing | Offline pytest suite with mocked cloud dependencies |
| Communication | Documented methods, limitations and validation plans |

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

## Honest evaluation notes

I deliberately documented what these results do and don't show:

- **Target is observed sales, not true demand.** Stockouts suppress sales, so low sales during an out-of-stock period are not treated as low demand.
- **The model under-forecasts slightly** (bias −5.40%).
- **Interval coverage is 77.46%**, just below the 80% nominal target. Improving this is a listed next step.
- **Inventory results are simulations.** In the reported run, the calibrated P90 policy achieved a higher fill rate than the baseline policy but at a higher simulated cost, under stated assumptions. These are scenario results, not measured business savings.
- **Experiments are not directly comparable.** Multi-horizon and external research results use different evaluation designs from the one-day-ahead benchmark.

Details: [docs/results/](docs/results/) · [Advanced research notes](docs/ADVANCED_INVENTORY_AND_FORECAST_RESEARCH.md)

## Repository map

| Path | Purpose |
|---|---|
| `api/main.py` | FastAPI artifact API |
| `dashboard/app.py` | Streamlit application |
| `src/train_model.py` | Point-forecast training |
| `src/train_quantile_models.py` | Quantile forecasting and interval calibration |
| `src/simulate_inventory.py` | Inventory policy simulation |
| `src/inventory_optimizer.py` | Store-level replenishment optimization |
| `scripts/` | Ingestion, EDA, diagnostics, reporting and backtests |
| `experiments/` | Demand segmentation, wavelet and forecast research |
| `tests/` | Offline regression and data-contract tests |
| `.github/workflows/` | Reproducible workflows and CI |
| `docs/` | Setup, deployment, methodology and results |

---

## Try it yourself

### Quickest option: synthetic demo (no credentials needed)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r api/requirements.txt -r dashboard/requirements.txt
python scripts/run_small_demo.py --output-dir demo_output
```

This writes synthetic forecast, inventory simulation and summary outputs. They show the workflow only and are not benchmark results.

### Full stack (requires private R2 data)

1. Set `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` and `R2_BUCKET` as GitHub Actions secrets, then run the ingestion workflow ([docs/DATA_INGESTION.md](docs/DATA_INGESTION.md)).
2. Start the API:
   ```bash
   cd api
   export R2_ACCOUNT_ID="..." R2_ACCESS_KEY_ID="..." R2_SECRET_ACCESS_KEY="..." R2_BUCKET="..."
   uvicorn main:app --reload   # docs at http://localhost:8000/docs
   ```
3. Start the dashboard in a second terminal:
   ```bash
   cd dashboard
   export API_BASE_URL="http://localhost:8000"
   streamlit run app.py
   ```

On Windows PowerShell, set variables with `$env:NAME="value"`.

### Run the tests

```bash
python -m compileall -q api dashboard src scripts experiments tests
pytest -q tests
```

Tests are offline and mock R2 access. CI also runs Ruff.

## Deployment

- **API:** Render, using the root [render.yaml](render.yaml). Requires the four R2 credentials plus `GROQ_API_KEY` (used only for optional stakeholder brief generation).
- **Dashboard:** Streamlit Community Cloud, with `API_BASE_URL` pointing at the deployed API.
- Secrets stay server-side and are never committed. See [docs/APP_DEPLOYMENT.md](docs/APP_DEPLOYMENT.md).

## Data and reproducibility

- **Source:** [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) (CC BY 4.0). Raw files are downloaded, checksum-verified and stored in private R2 (`raw/train.parquet`, `raw/eval.parquet`), not in this repo.
- **Validation design:** the latest 14 distinct training dates are held out for validation, and final metrics come from the separate evaluation partition. See [Validation and monitoring](docs/VALIDATION_AND_MONITORING.md).

## Roadmap

1. Score frozen models on a later, untouched time period before any production promotion.
2. Reconstruct stockout-censored demand with a validated method.
3. Improve interval coverage across time and stockout-exposure segments.
4. Verify every feature is available at real forecast issuance time.
5. Stress-test inventory policies under realistic lead times and multiple cost assumptions.
6. Version reports with the code commit, data snapshot and configuration.

## Documentation

[Data ingestion](docs/DATA_INGESTION.md) · [R2 processing](docs/R2_PROCESSING.md) · [Deployment](docs/APP_DEPLOYMENT.md) · [Validation](docs/VALIDATION_AND_MONITORING.md) · [Research](docs/ADVANCED_INVENTORY_AND_FORECAST_RESEARCH.md) · [Later holdout](docs/LATER_HOLDOUT_READINESS.md) · [Small-data demo](docs/SMALL_DATA_DEMO.md) · [Results](docs/results/)

## Attribution and license

The FreshRetailNet-50K dataset is distributed under **CC BY 4.0**. Retain attribution to the dataset authors when redistributing or publishing derived work, and see the [dataset card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) for its terms.

The repository's code license has not yet been specified.

---

**Built by [Harshith Patali](https://github.com/Harshithpatali)** · Open to data science, ML engineering and analytics roles. Connect with me on [LinkedIn](#) or reach me at [email](#).
