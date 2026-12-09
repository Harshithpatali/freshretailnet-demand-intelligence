# External FreshRetailNet-LT decision report

**As-of date:** 9 December 2026  
**Decision:** **Do not promote the calibrated specialist. Retain the seasonal-naive baseline for this external cohort.**  
**Latest evidence:** [FreshRetailNet-LT External Temporal and Inventory Validation #48277852176](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277852176), run against merge commit 43e814ba8a986d075103b9ef6847df3807fe7f03.

## Executive summary

The main-branch external validation workflow completed successfully. It evaluated 3,000 store-product series across five chronological folds and 70 target dates, using 500 paired cluster-bootstrap replicates. The challenger did not show consistent improvement:

- At 1 day, MAE and WAPE favoured the baseline; the RMSE difference was not conclusive.
- At 7 days, the challenger improved RMSE slightly, but MAE and WAPE favoured the baseline.
- At 14 days, the challenger improved RMSE slightly, while MAE and WAPE differences were not conclusive.
- In the 70-day inventory simulations, calibrated-specialist fill was slightly lower than baseline fill in every reported scenario.

The correct decision is **not to promote** the challenger. Keep these external-cohort results separate from the original FreshRetailNet-50K benchmark.

## Paired cluster-bootstrap results

Positive error improvement favours the challenger; a negative value means the challenger is worse than the baseline. The intervals quantify cross-sectional store-product sampling uncertainty conditional on the tested time windows, not uncertainty across future time windows.

| Horizon | Metric | Challenger improvement | 95% interval | Interpretation |
|---|---|---:|---:|---|
| 1 day | MAE | -0.197% | [-0.247%, -0.138%] | Baseline favoured |
| 1 day | RMSE | -0.013% | [-0.068%, +0.053%] | No clear difference |
| 1 day | WAPE | -0.0619 pp | [-0.0777, -0.0434] pp | Baseline favoured |
| 7 days | MAE | -0.129% | [-0.227%, -0.041%] | Baseline favoured |
| 7 days | RMSE | +0.131% | [+0.004%, +0.254%] | Small challenger gain |
| 7 days | WAPE | -0.0442 pp | [-0.0779, -0.0144] pp | Baseline favoured |
| 14 days | MAE | -0.092% | [-0.194%, +0.025%] | No clear difference |
| 14 days | RMSE | +0.207% | [+0.075%, +0.347%] | Small challenger gain |
| 14 days | WAPE | -0.0336 pp | [-0.0703, +0.0090] pp | No clear difference |

The bootstrap covered 202,461 evaluation rows at H1, 199,996 at H7 and 196,761 at H14, across 3,000 store-product clusters, five test folds and 70 target dates.

## 70-day inventory scenario results

| Scenario | Current LightGBM baseline | Calibrated specialist |
|---|---:|---:|
| 1-day lead / 1-day review | 90.50% fill | 90.29% fill |
| 3-day lead / 1-day review | 88.38% fill | 88.06% fill |
| 7-day lead / 1-day review | 84.58% fill | 84.07% fill |
| 7-day lead / 7-day review, 14-day capacity, 7-day order cap, MOQ 6, pack size 6 | 67.06% fill | 66.69% fill |

In the constrained final scenario, both policies achieved about 67% fill. The simulation used 2,613 store-product series and a 70-day horizon. Lead times, review periods, storage limits, order caps, MOQ, pack size and cost assumptions are scenario inputs, not measured retailer constraints.

## Separate service-level optimizer evidence

The service-level-constrained optimizer has its own completed run, [#46145312984](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46145312984), from 28 November 2026. Its source code and manifest identify its input as the separate FreshRetailNet-LT population. It must not be combined with the FreshRetailNet-50K point/quantile benchmark.

| Scenario | Target fill | Theoretical expected fill | Empirical fill | Capacity-limited stores |
|---|---:|---:|---:|---:|
| balanced_90pct | 90% | 94.17% | **79.63%** | 57 / 842 |
| constrained_90pct | 90% | 71.06% | **60.10%** | 842 / 842 |
| tight_95pct | 95% | 49.77% | **42.50%** | 842 / 842 |

All three aggregate scenarios missed their target empirically. A requested target or theoretical expected fill must not be represented as achieved service.

## Cohort and target boundaries

FreshRetailNet-LT is a separate public dataset population. The external temporal/inventory workflow is not a later holdout on the original FreshRetailNet-50K series. The main original-cohort target, sale_amount, is globally normalized **observed sales**, not raw units, revenue, profit or uncensored latent demand. Stockouts can censor observed sales.

Do not pool the external cohort's metrics or service rates with the original FreshRetailNet-50K point forecast, quantile coverage or later-holdout gate.

## Decision and next gate

1. Retain the simpler baseline as the reported model for this external cohort.
2. Do not claim the calibrated specialist is a consistent improvement.
3. Keep the inventory results as scenario evidence, not production service-level guarantees.
4. Require a genuinely later, independently sourced holdout from the original FreshRetailNet-50K population before final original-cohort promotion.
5. For operational decisions, obtain retailer-specific on-hand inventory, receipts, lead-time distributions, pack/MOQ constraints, expiry/spoilage data and approved cost inputs.

## Reproducibility

- [Main-branch external validation workflow #48277852176](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277852176)
- [Earlier service-level optimizer workflow #46145312984](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46145312984)
- [Validation and monitoring guide](VALIDATION_AND_MONITORING.md)
- [Original-cohort evidence status](EVIDENCE_STATUS_2026-12-09.md)
