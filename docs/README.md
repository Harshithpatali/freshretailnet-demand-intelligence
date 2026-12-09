# Project documentation

Use this page as the navigation map for the repository. The root [README](../README.md) is the recruiter-facing project overview; these documents contain the implementation and evidence details.

## Start here

| Goal | Document |
|---|---|
| Understand the project, results and limitations | [Project README](../README.md) |
| Run the app locally or deploy it | [App deployment](APP_DEPLOYMENT.md) |
| Reproduce the main evaluation workflow | [One-command evaluation](ONE_COMMAND_EVALUATION.md) |
| Check current metrics, workflow runs and remaining gates | [Evidence status](EVIDENCE_STATUS_2026-12-09.md) |

## Methodology and validation

| Topic | Document |
|---|---|
| Temporal validation, feature availability and monitoring | [Validation and monitoring](VALIDATION_AND_MONITORING.md) |
| Stockout-censored observed sales and demand interpretation | [Stockout-censored demand](STOCKOUT_CENSORED_DEMAND.md) |
| Requirements for a future untouched evaluation | [Later holdout readiness](LATER_HOLDOUT_READINESS.md) |
| External FreshRetailNet-LT cohort and validation design | [FreshRetailNet-LT validation](FRESHRETAILNET_LT_VALIDATION.md) |
| Final model and promotion decisions | [Final validation and promotion](FINAL_VALIDATION_AND_PROMOTION.md) |
| Executive summary of model decisions | [Executive decision report](EXECUTIVE_DECISION_REPORT.md) |

## Data and operations

- [Data ingestion](DATA_INGESTION.md)
- [R2 processing](R2_PROCESSING.md)
- [Artifact failure handling](ARTIFACT_FAILURE_HANDLING.md)
- [Deployed performance benchmark](DEPLOYED_PERFORMANCE_BENCHMARK.md)
- [Small synthetic demo](SMALL_DATA_DEMO.md)

## Experiment results

Detailed reports and their cohort boundaries are maintained under [results/](results/):

- Point forecast benchmark and monitoring.
- Quantile interval evaluation and conditional calibration.
- Stockout-censoring sensitivity.
- Segment rolling backtests and forecast research comparisons.
- Inventory simulation, scenario backtests and optimizer results.

Research notes are in [advanced inventory and forecast research](ADVANCED_INVENTORY_AND_FORECAST_RESEARCH.md). Experimental workflows are reproducibility tools; their completion does not imply that a challenger model was promoted or an operational target was achieved.
