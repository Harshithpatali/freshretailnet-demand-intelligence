# Executive model decision report

**Project:** FreshRetailNet Demand Intelligence  
**Decision:** **Do not promote the calibrated challenger; retain the current baseline for the external evaluation.**  
**Evidence:** FreshRetailNet-LT v1.0 external rolling evaluation, five chronological folds, 3,000 selected store-product series, 70 target dates, 500 paired cluster-bootstrap replicates.

## Executive summary

The external validation workflow completed data ingestion, strict schema and consistency audits, rolling forecast evaluation and inventory scenario simulations. The calibrated challenger did not produce a consistent improvement over the seasonal-naive baseline:

- MAE and WAPE are slightly worse for the challenger at 1-, 7- and 14-day horizons.
- RMSE is marginally better at 7 and 14 days, but the absolute improvements are small.
- The 14-day MAE and WAPE bootstrap intervals cross zero.
- Simulated fill rates are slightly lower for the challenger in both reported inventory scenarios.

The correct decision is to retain the simpler baseline in this external experiment. The challenger should remain a research candidate, not the selected model.

## Forecast metrics

| Horizon | Model | MAE | RMSE | WAPE |
|---|---|---:|---:|---:|
| 1 day | Seasonal-naive baseline | 0.512200 | 0.810287 | 31.43755% |
| 1 day | Calibrated challenger | 0.513225 | 0.810798 | 31.50044% |
| 7 days | Seasonal-naive baseline | 0.561840 | 0.872176 | 34.27958% |
| 7 days | Calibrated challenger | 0.562563 | 0.870563 | 34.32372% |
| 14 days | Seasonal-naive baseline | 0.602842 | 0.922348 | 36.58082% |
| 14 days | Calibrated challenger | 0.603351 | 0.920163 | 36.61166% |

## Paired cluster-bootstrap results

Positive error improvement favours the challenger.

| Horizon | Metric | Challenger improvement | 95% interval |
|---|---|---:|---:|
| 1 day | MAE | -0.200% | [-0.244%, -0.151%] |
| 1 day | RMSE | -0.063% | [-0.116%, -0.006%] |
| 1 day | WAPE | -0.0629 pp | [-0.0773, -0.0469] pp |
| 7 days | MAE | -0.129% | [-0.242%, -0.034%] |
| 7 days | RMSE | +0.185% | [+0.054%, +0.321%] |
| 7 days | WAPE | -0.0441 pp | [-0.0822, -0.0117] pp |
| 14 days | MAE | -0.084% | [-0.191%, +0.032%] |
| 14 days | RMSE | +0.237% | [+0.098%, +0.369%] |
| 14 days | WAPE | -0.0308 pp | [-0.0690, +0.0118] pp |

These intervals quantify store-product sampling uncertainty conditional on the selected temporal windows. They do not quantify uncertainty across future time windows.

## Inventory scenario results

| Scenario | Baseline fill rate | Challenger fill rate |
|---|---:|---:|
| 7-day lead, daily review, unconstrained | 84.4751% | 84.1110% |
| 7-day lead, 7-day review, 14-day capacity, 7-day order cap, pack size 6 | 66.8009% | 66.6255% |

The simulation used normalized observed-sales proxies and illustrative inputs: initial stock 0, holding cost 0.05 per unit-day, shortage penalty 2.0 per unit and ordering cost 5.0 per order. These are scenario outputs, not observed service levels, actual procurement decisions or measured financial savings.

## Data and evaluation scope

The external dataset contains 7,869,549 training rows and 70,000 official evaluation rows. The ingestion audit found zero top-level nulls across all 19 fields, zero nested nulls in the two hourly arrays, zero stock-count mismatches and zero daily/hourly sales reconciliation failures.

The rolling experiment selected 3,000 series from the external evaluation population, evaluated five chronological 14-day test folds and reported results over 70 target dates from 2025-05-12 to 2025-07-20.

**Important cohort boundary:** FreshRetailNet-LT is a different population from the original FreshRetailNet-50K data. The external rolling experiment is not a frozen-model test on the original 50,000 store-product series. Keep the original benchmark metrics and external rolling metrics separate.

## Decision and next gate

1. Keep the existing baseline as the reported external benchmark.
2. Do not label the calibrated challenger as an improvement or promote it to the dashboard's recommended model.
3. Preserve the challenger and its experiment artifacts for further analysis.
4. Require a new, untouched temporal window before making a future promotion decision.
5. For operational inventory decisions, obtain actual on-hand inventory, receipts, supplier lead-time distributions, pack/MOQ constraints, expiry/spoilage data and retailer-approved cost inputs.
6. Continue to describe the target as **observed sales**, not unconstrained demand.

## Reproducibility

- [Detailed external validation report](FRESHRETAILNET_LT_VALIDATION.md)
- [GitHub Actions validation workflow](../.github/workflows/freshretailnet-lt-validation.yml)
- [Latest expanded-audit run](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46591133369)
- [Executive dashboard source](../dashboard/pages/1_Executive_Decision_Brief.py)
