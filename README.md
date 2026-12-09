# FreshRetailNet Demand Intelligence

## Retail demand forecasting and inventory decision support

FreshRetailNet Demand Intelligence is an end-to-end machine learning and analytics project for forecasting daily retail sales and evaluating inventory replenishment decisions. It combines a reproducible data-ingestion workflow, leakage-aware feature engineering, LightGBM forecasting, quantile prediction, inventory simulation, a FastAPI serving layer, and a Streamlit dashboard.

The project is built around a practical retail question: **how can a retailer use historical sales patterns to make better replenishment decisions while understanding the uncertainty and limitations in the forecast?**

[![Quality checks](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/workflows/app-quality.yml/badge.svg)](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/workflows/app-quality.yml)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![LightGBM](https://img.shields.io/badge/LightGBM-forecasting-brightgreen)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B)
![Cloudflare R2](https://img.shields.io/badge/Cloudflare-R2-F38020)

**Project links:** [Live dashboard](https://freshretailnet-demand-intelligence-v1.streamlit.app/) · Executive decision brief (open it from the dashboard's page navigation) · [Evidence status](docs/EVIDENCE_STATUS_2026-12-09.md) · [Source repository](https://github.com/Harshithpatali/freshretailnet-demand-intelligence)

The API is hosted on a free service tier and may take additional time to respond after a period of inactivity while the service starts.

---

## 1. Project overview

Fresh-food retail operations involve a recurring trade-off between product availability and inventory waste. Ordering too much can increase holding costs and spoilage; ordering too little can result in stockouts and missed sales.

This project develops a forecasting and decision-support workflow using the [FreshRetailNet-50K dataset](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K). It focuses on daily observed-sales forecasting at store–product level and uses the resulting predictions as inputs to inventory-policy analysis. The dataset's `sale_amount` is globally normalized observed sales, not raw physical units, revenue or profit; stockouts can also censor the observed-sales target.

The workflow covers:

1. Source-data ingestion and checksum verification.
2. Data profiling and exploratory analysis.
3. Chronological feature engineering designed to reduce temporal leakage.
4. Point forecasting and probabilistic forecasting with LightGBM.
5. Evaluation against a seasonal-naive benchmark.
6. Inventory-policy simulation and replenishment optimization.
7. Publication of model outputs and reports to Cloudflare R2.
8. API-based delivery of results to an interactive Streamlit dashboard.

The application is intended as a reproducible portfolio project and a technical demonstration. Simulated inventory outcomes should not be interpreted as measured savings from a live retail operation.

## 2. Forecasting results

### One-day-ahead evaluation

The point-forecast model was evaluated on the held-out evaluation period from **26 June to 2 July 2024**, containing **350,000 evaluation rows**. Results are compared with a seasonal-naive lag-7 baseline.

| Metric | LightGBM | Seasonal-naive baseline | Relative improvement |
|---|---:|---:|---:|
| **WAPE** | **35.23%** | 41.83% | **15.8% lower** |
| MAE | **0.420** | 0.499 | **15.8% lower** |
| RMSE | **0.721** | 0.836 | **13.7% lower** |
| Bias | **+2.11%** | +0.28% | Small positive aggregate model bias |

These are the held-out feature-contract v1 results from [the successful point-forecast training run](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851157). The seven-day evaluation spans 26 June to 2 July 2024 and contains 350,000 rows. Validation performance was stronger (MAE 0.367, WAPE 32.60%), but those are not the headline held-out results. The dataset target is globally normalized observed sales, not raw physical units or revenue.

### Quantile forecasting

In addition to point predictions, the project trains quantile models to estimate P10, P50 and P90 forecasts. These estimates provide a representation of forecast uncertainty that can be used when comparing inventory policies under different service-level assumptions.

The main-branch feature-contract v1 quantile rerun completed successfully on 9 December 2026 ([run #48277851374](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851374)). On the held-out evaluation partition, the raw P10–P90 interval covered **73.95%** of observations (mean width 1.158); global split-conformal calibration raised coverage to **77.28%** (mean width 1.210), still below the 80% nominal target. Coverage by contemporaneous stockout exposure was 79.59% (0h), 76.01% (1–2h), 77.53% (3–5h), 79.75% (6–9h), 72.85% (10–15h) and only **42.89%** (16h+, 12,541 rows). Candidate conditional and risk-conditioned calibrations did not resolve the 16h+ failure (43.21% and 43.56% respectively). The interval is **not** an 80% service guarantee and is not promoted for high-stockout decisions.

### Inventory analysis

Forecast outputs are also used in inventory-policy simulations and a service-level-constrained replenishment optimizer. The analysis considers trade-offs between simulated service levels and costs under configurable assumptions.

The inventory evidence is deliberately separated by dataset. The service-level optimizer consumes the **separate FreshRetailNet-LT population**, not the original FreshRetailNet-50K benchmark. Its last verified 90% target scenario reported 79.63% empirical fill (not 90%); constrained 90% and tight 95% scenarios achieved only 60.10% and 42.50% empirical fill. All scenarios missed their requested aggregate service target. A newer 70-day FreshRetailNet-LT simulation also showed no fill-rate gain from the calibrated specialist: 90.50% vs 90.29% (1-day lead/review), 88.38% vs 88.06% (3-day lead/1-day review), 84.58% vs 84.07% (7-day lead/1-day review), and 67.06% vs 66.69% under the constrained 7-day lead/7-day review case. These are simulated observed-sales-proxy outcomes, not retailer service guarantees, operational outcomes or measured financial savings. See the [evidence status report](docs/EVIDENCE_STATUS_2026-12-09.md) for population boundaries and workflow references.

Detailed evaluation outputs and experiment reports are available in [docs/results/](docs/results/) and [the advanced inventory and forecast research notes](docs/ADVANCED_INVENTORY_AND_FORECAST_RESEARCH.md).

### External temporal validation and model decision

A separate public cohort, FreshRetailNet-LT v1.0, was ingested and audited: 7,869,549 training rows, 70,000 official evaluation rows, 19 fields, zero audited nulls and zero stock-count or daily/hourly sales reconciliation failures. A five-fold rolling evaluation covered 3,000 store-product series and 70 target dates. The calibrated challenger did **not** consistently beat the seasonal-naive baseline: MAE and WAPE were slightly worse at 1-, 7- and 14-day horizons. The current decision is **do not promote the challenger**. This external cohort is not the original FreshRetailNet-50K population; keep its metrics separate from the original benchmark.

See the [executive model decision report](docs/EXECUTIVE_DECISION_REPORT.md), [stockout-censored demand explanation](docs/STOCKOUT_CENSORED_DEMAND.md), and [one-command evaluation guide](docs/ONE_COMMAND_EVALUATION.md).

---

## 3. Methodology and implementation

### Data ingestion and storage

The source dataset is retrieved through a controlled ingestion workflow. Downloaded files are checksum-verified before being uploaded to a private Cloudflare R2 bucket. Raw data is kept outside the Git repository; the application and modelling workflows retrieve the required objects from R2.

The expected raw-data object keys are:

```text
raw/train.parquet
raw/eval.parquet
```

GitHub Actions is used to run reproducible ingestion and processing workflows. Storage credentials are supplied through environment variables or repository/service secrets and are not included in source control.

### Exploratory data analysis

The project includes dataset-level profiling and exploratory analysis for the source fields and store–product observations. The published analysis covers:

- Dataset coverage, date ranges and store/product counts.
- Missing values, distinct values and duplicate-key diagnostics.
- Numeric feature distributions and categorical value frequencies.
- Daily and hourly observed-sales patterns.
- Relationships between numeric fields.
- Descriptive comparisons across weekday, calendar, discount and stockout-exposure groups.
- Store- and product-level summaries.

These analyses are descriptive. In particular, differences across discount, calendar or stockout groups are not interpreted as causal effects.

### Forecast-time feature contract

The point and quantile training pipelines use an explicit feature allowlist rather than admitting every source column that is not on a denylist. The allowed predictors are static entity identifiers, deterministic calendar fields and historical sales/stock features shifted to precede the forecast date. Target-day discount, realized weather, holiday and activity fields are excluded because the public source files do not provide timestamped evidence that these values were available at the forecast issue time. New source columns fail closed until their availability is reviewed.

The feature contract is versioned and recorded in training metrics/manifests. Both point and quantile models have been retrained under contract `2026-12-09-v1`; the headline point metrics above come from the new run. The interval results remain below target and are explicitly not promoted.

### Feature engineering and temporal validation

The forecasting pipeline uses chronological lag and rolling-history features. The feature design excludes same-day sales and stock observations from predictors, helping prevent information from the forecast target period from leaking into the model.

The latest 14 distinct dates in the training data are reserved for validation. Final reported benchmark metrics are calculated on the separate evaluation partition. The training and evaluation design is documented in the training scripts and [validation and monitoring guide](docs/VALIDATION_AND_MONITORING.md).

### Forecasting and evaluation

LightGBM is used for the point-forecasting pipeline and for quantile forecasting. Model evaluation includes:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Weighted Absolute Percentage Error (WAPE).
- Aggregate forecast bias.
- Quantile pinball loss.
- Prediction-interval coverage.

The seasonal-naive lag-7 forecast provides a reference baseline. Reporting model performance alongside a baseline makes it possible to assess whether the additional modelling complexity improves on a simple time-series benchmark.

### Inventory simulation and optimization

Forecasts are passed into inventory analysis components that simulate replenishment policies and evaluate service-level and cost trade-offs. The simulation uses explicit assumptions for lead times, review periods, holding costs, shortage penalties and ordering costs.

The optimizer evaluates replenishment decisions subject to service-level constraints. Since the inputs and costs are scenario assumptions, the resulting policy comparisons are useful for sensitivity analysis and decision support, but do not establish real-world business impact without operational validation.

---

## 4. System architecture

The project separates data preparation and model workflows from the application-serving layer. Model artifacts and reports are stored in R2, the FastAPI service exposes read-only endpoints, and the Streamlit application consumes those endpoints.

```mermaid
flowchart LR
    A[FreshRetailNet-50K] --> B[GitHub Actions ingestion]
    B --> C[(Private Cloudflare R2)]
    C --> D[Feature engineering and model workflows]
    D --> E[(Models, predictions and reports in R2)]
    D --> F[Backtests and research experiments]
    F --> E
    E --> G[FastAPI read-only API]
    G --> H[Streamlit dashboard]
```

### Application components

| Component | Responsibility |
|---|---|
| FreshRetailNet-50K | Source data for retail time-series analysis and forecasting |
| GitHub Actions | Automated ingestion, processing and quality workflows |
| Cloudflare R2 | Private object storage for raw data and published artifacts |
| Python and Pandas | Data preparation, feature engineering and analytical workflows |
| LightGBM | Point and quantile forecasting |
| FastAPI | Read-only API for published model outputs and analytical reports |
| Streamlit | Interactive dashboard for forecasts, evaluation and inventory analysis |
| Groq API | Optional generation of stakeholder-oriented summaries from published evidence |

The Groq integration is optional and is used for stakeholder-brief generation. It is not part of the forecasting model itself.

## 5. Technology and engineering practices

| Area | Tools and implementation |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy, Parquet |
| Forecasting | LightGBM, lag-based and rolling time-series features |
| Forecast evaluation | MAE, RMSE, WAPE, bias, pinball loss and interval coverage |
| Data storage | Cloudflare R2 |
| API | FastAPI |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Automation | GitHub Actions |
| Deployment | Render and Streamlit Community Cloud |
| Testing and code quality | pytest, Ruff, Python compile checks |
| Optional language-model integration | Groq API |

The repository includes offline tests that mock cloud-storage access, static checks through Ruff, and automated quality workflows. The tests validate local application behaviour and selected data contracts; they do not replace live infrastructure monitoring or a full end-to-end production test.

---

## 6. Repository structure

The existing project structure is organized by application layer and workflow responsibility.

| Path | Description |
|---|---|
| `api/main.py` | FastAPI application and artifact-serving endpoints |
| `dashboard/app.py` | Streamlit dashboard and page-level application logic |
| `dashboard/pages/1_Executive_Decision_Brief.py` | External validation executive decision dashboard |
| `dashboard/presentation.py` | Helpers for presenting structured API data |
| `src/train_model.py` | Point-forecast model training |
| `src/train_quantile_models.py` | Quantile forecasting and interval calibration |
| `src/simulate_inventory.py` | Inventory-policy simulation |
| `src/inventory_optimizer.py` | Store-level replenishment optimization |
| `scripts/` | Data ingestion, EDA, diagnostics, reporting, backtesting and one-command validation launcher |
| `experiments/` | Demand segmentation, wavelet and forecasting research experiments |
| `tests/` | Offline regression tests and data-contract checks |
| `.github/workflows/` | Automated ingestion, modelling and quality workflows |
| `docs/` | Setup, deployment, methodology, validation and experiment documentation |

---

## 7. Run locally

The repository supports a synthetic demonstration that does not require private R2 credentials. The full data-backed application requires access to the private R2 objects.

### Requirements

- Python 3.11.
- Git.
- R2 credentials for the full data-backed application.
- Groq API key only if the optional stakeholder-brief generation is required.

### Option A: Run the synthetic demonstration

From the repository root:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r api/requirements.txt -r dashboard/requirements.txt

python scripts/run_small_demo.py --output-dir demo_output
```

The demonstration generates synthetic forecast, inventory-simulation and summary outputs. It is intended to illustrate the workflow and is not a reproduction of the FreshRetailNet benchmark results.

### Option B: Run the full application

The full application requires the raw and published artifacts in the configured private R2 bucket.

First, configure the following environment variables for the API:

```text
R2_ACCOUNT_ID
R2_ACCESS_KEY_ID
R2_SECRET_ACCESS_KEY
R2_BUCKET
```

From the repository root, start the API:

```bash
cd api

# Set the R2 environment variables in your shell before starting the service.
uvicorn main:app --reload
```

The interactive API documentation is available at:

```text
http://localhost:8000/docs
```

In a separate terminal, configure the dashboard to use the local API and start Streamlit:

```bash
cd dashboard

# macOS / Linux
export API_BASE_URL="http://localhost:8000"

# Windows PowerShell
$env:API_BASE_URL = "http://localhost:8000"

streamlit run app.py
```

Do not commit R2 credentials or API keys to the repository. Use local environment variables for development and the relevant secret-management settings for deployed services.

---

## 8. Tests and quality checks

Run the test suite from the repository root:

```bash
python -m compileall -q api dashboard src scripts experiments tests
pytest -q tests
```

The GitHub Actions quality workflow also runs Python compilation, Ruff static checks and offline API/forecasting tests.

The automated tests are designed to run without access to the private R2 bucket. Cloud operations are mocked where appropriate. A passing offline test suite therefore demonstrates application-level regression coverage, not the availability of external services or the correctness of every deployed artifact.

The current quality workflow can be monitored from the [GitHub Actions page](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions).

## 9. Deployment

### FastAPI service

The API is configured for deployment on Render using the root [render.yaml](render.yaml). The deployed service requires the R2 environment variables listed above. Configure `GROQ_API_KEY` only when optional stakeholder-brief generation is enabled.

### Streamlit dashboard

The dashboard is deployed on Streamlit Community Cloud. Set `API_BASE_URL` to the public URL of the deployed FastAPI service.

### Operational considerations

The API uses a free service tier and may experience a cold start after inactivity. The first request after the service has slept can take longer than subsequent requests. The dashboard and API also depend on the availability of the configured R2 bucket and published artifacts.

For deployment configuration and troubleshooting, refer to [docs/APP_DEPLOYMENT.md](docs/APP_DEPLOYMENT.md).

---

## 10. Evaluation boundaries and known limitations

The reported results should be interpreted in the context of the dataset, target definition and evaluation design.

1. **Observed sales are not necessarily unconstrained demand.** The model predicts observed `sale_amount`. When a product is unavailable, recorded sales may be lower than the demand that would have occurred if stock had been available. The model should not be described as directly estimating latent demand.
2. **Bias must be tied to the forecast output and run.** The latest point LightGBM reports +2.11% signed bias using (prediction − observed sales) / observed sales, indicating modest aggregate over-forecasting. The separate quantile-model P50 monitor reports −2.11%; do not combine those values or reuse the older pre-contract −5.40% figure as the current point-model result.
3. **Prediction intervals are not yet at their nominal coverage.** The calibrated P10–P90 interval achieved 77.28% coverage against an 80% target; coverage falls to 42.89% for observations with 16h+ contemporaneous stockout exposure.
4. **Inventory outputs are simulation results.** Fill rates and costs depend on the configured lead times, review periods, holding costs, shortage penalties and ordering costs. They are not measured business savings.
5. **Descriptive patterns are not causal estimates.** Associations across discounts, calendar indicators, stockout exposure and observed sales do not establish causal effects.
6. **Different experiments use different evaluation designs.** Multi-horizon experiments and external research comparisons should not be directly compared with the one-day-ahead benchmark unless their populations, horizons and evaluation protocols are aligned.
7. **Offline tests do not validate live infrastructure.** Mocked R2 tests do not establish that deployed credentials, network connectivity or remote artifacts are currently available.

These limitations are treated as part of the project evaluation rather than hidden from the reported results.

## 11. Further work

The next development priorities are focused on improving the validity and operational usefulness of the existing workflow:

1. Evaluate frozen models on a later, untouched time period before considering model promotion.
2. Investigate stockout-censored demand using a validated reconstruction method.
3. Improve and monitor quantile interval coverage across time and stockout-exposure segments.
4. Verify that every feature is available at the actual forecast issuance time.
5. Stress-test inventory policies under realistic lead times, replenishment constraints and multiple cost assumptions.
6. Version published reports with the code commit, data snapshot, evaluation dates and configuration.
7. Benchmark API response times and dashboard loading behaviour against the deployed service and actual artifact sizes.

---

## 12. Documentation

Additional technical details and experiment records are maintained in the repository:

- [Data ingestion and source setup](docs/DATA_INGESTION.md)
- [R2 processing](docs/R2_PROCESSING.md)
- [Application deployment](docs/APP_DEPLOYMENT.md)
- [Deployed API and dashboard performance benchmark](docs/DEPLOYED_PERFORMANCE_BENCHMARK.md)
- [Validation backlog and promotion status](docs/VALIDATION_BACKLOG_STATUS.md)
- [Validation and monitoring](docs/VALIDATION_AND_MONITORING.md)
- [Advanced inventory and forecasting research](docs/ADVANCED_INVENTORY_AND_FORECAST_RESEARCH.md)
- [FreshRetailNet-LT external temporal validation and inventory results](docs/FRESHRETAILNET_LT_VALIDATION.md)
- [Executive model decision report](docs/EXECUTIVE_DECISION_REPORT.md)
- [Stockout-censored demand explanation](docs/STOCKOUT_CENSORED_DEMAND.md)
- [One-command external evaluation guide](docs/ONE_COMMAND_EVALUATION.md)
- [Later holdout readiness](docs/LATER_HOLDOUT_READINESS.md)
- [Synthetic small-data demonstration](docs/SMALL_DATA_DEMO.md)
- [Experiment results](docs/results/)

## 13. Dataset attribution and code license

The FreshRetailNet-50K dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license. Anyone redistributing or publishing derived work should retain appropriate attribution and consult the [dataset card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) for the applicable terms.

A separate license for this repository's source code has not been specified. Do not assume that the dataset license also licenses the project code.

---

## Author

**Harshith Patali**

[GitHub](https://github.com/Harshithpatali) · [LinkedIn](https://linkedin.com/in/harshith-devaraja-087ba0228)

Interested in data science, machine learning, forecasting, analytics engineering and applied machine learning systems.
