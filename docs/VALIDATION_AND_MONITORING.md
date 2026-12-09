# Validation, censoring, inventory scenarios and monitoring

This document describes the extended validation work added to the repository. The workflows publish results only after they complete and verify their R2 uploads; source code or a workflow being present is not evidence that a result has completed.

## 0. Forecast-time feature contract

The shared point-forecast feature builder now uses an explicit allowlist: static store/product identifiers, deterministic calendar fields, and historical sales/stock features shifted or rolled over prior observations. It does not dynamically admit every unexcluded source column. Dataset-supplied target-day discount, holiday/activity indicators and realized weather measurements are excluded because the public files do not provide timestamped issue-time vintages proving they were available before a forecast was issued. New source columns fail closed in the point and quantile training workflows until their availability is reviewed.

The multi-horizon segmentation experiment may use a numeric price/promotion covariate only after joining its previous-observation value from the raw history. It never uses the target-day value. A planned discount feed or weather forecast can be considered later only with a documented publication timestamp and forecast cutoff.

Both primary training workflows have now completed under feature contract 2026-12-09-v1. The main-branch point run [#48277851157](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851157) and quantile run [#48277851374](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851374) succeeded and published their manifests and evaluation artifacts. The feature contract passed in both runs. Their latest metrics and the remaining limitations are recorded in [Evidence status](EVIDENCE_STATUS_2026-12-09.md).

## 1. Temporal validation

The segment-specialist backtest uses five disjoint chronological test windows (ROLLING_FOLDS=5 by default), an expanding training history and a preceding seven-day validation block. Each horizon is paired only when the target date is exactly 1, 7 or 14 calendar days ahead. The test block length is constrained by the available date history; the fold audit records actual train, validation and test dates and row counts.

Selection and segment calibration use validation data only. The prospective specialist gate uses previous validation decisions and never test outcomes. A specialist is fitted once per segment/fold and the same fitted model produces both validation and test predictions.

Run: **Segment Specialist Multi-Window Rolling Backtest**.

## 2. Paired cluster-bootstrap uncertainty

Confidence intervals are computed after model predictions have been saved. The post-hoc script reads segment_rolling_backtest_predictions.csv from R2 and does not train models again.

It first aggregates sufficient statistics by store-product cluster, then performs batched multinomial resampling (500 replicates by default). The paired bootstrap retains all held-out rows for each sampled cluster and reports 95% percentile intervals for relative MAE/RMSE improvement, WAPE improvement in percentage points and bias change.

This quantifies cross-sectional cluster uncertainty conditional on the tested time windows. It does **not** quantify variation across future time periods and cannot replace additional temporal windows.

## 3. Demand-censoring sensitivity

scripts/demand_censoring_sensitivity.py estimates a transparent range of sales potentially missed during out-of-stock hours.

- Hourly rates are calculated from in-stock observations in raw/train.parquet, at store-product-hour level.
- Missing store-product-hour rates fall back to the global in-stock mean for that hour.
- The historical hourly rates are applied only to out-of-stock slots in raw/eval.parquet.
- The report publishes observed sales plus 0.5x, 1.0x and 1.5x the missing-sales proxy.

The central estimate assumes the historical in-stock sales rate is representative of demand in hours that were out of stock. That assumption may be false because demand can vary by hour, promotion, price and stockout mechanism. The resulting figures are **sensitivity scenarios, not identified latent demand or causal lost sales**. Do not use them as a training target without independent validation.

Run: **Demand Censoring Sensitivity**.

## 4. Inventory lead-time and replenishment constraints

The simulator now supports optional storage capacity, minimum order quantity, pack-size rounding, maximum order quantity and capacity/order limits expressed as multiples of average series forecast.

The scenario workflow compares:
- 1-day lead / 1-day review, unconstrained
- 3-day lead / 1-day review, unconstrained
- 7-day lead / 1-day review, unconstrained
- 1-day lead / 7-day review, unconstrained
- 7-day lead / 7-day review with 14 forecast-days of storage capacity, a 7 forecast-day order cap, MOQ 6 and pack size 6

Shortage penalties are also varied to 0.5x and 2.0x base assumptions for the 1-day/1-day and constrained 7-day/7-day cases.

The scaled capacity and order limits, MOQ and pack size are illustrative uniform assumptions, not measurements of actual retailer or supplier constraints. The simulator still uses observed sales as a demand proxy, deterministic lead times and does not model expiry, perishability, supplier calendars or stochastic replenishment.

Run: **Inventory Lead-Time and Constraint Scenarios**.

## 4. Forecast error, interval and drift monitoring

scripts/forecast_monitoring.py reads the quantile prediction artifact and reports:
- daily and aggregate MAE, RMSE, WAPE and signed bias;
- calibrated P10-P90 coverage and mean interval width;
- raw quantile crossing rate;
- PSI for observed sales, median forecasts, calibrated interval width and stockout exposure (when available);
- warning alerts for low coverage, high absolute bias, quantile crossing and high PSI.

PSI compares the first and second chronological halves of the current evaluation window. The default PSI labels (<0.10 low, 0.10-0.25 moderate, >=0.25 high) and monitoring alert thresholds are heuristics, not statistically calibrated service-level objectives.

The 9 December 2026 main-branch monitoring run [#48277851153](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851153) is a **retrospective batch monitor over the held-out evaluation artifact**. It reported calibrated P10-P90 coverage of 77.28% versus the 80% nominal target, with explicit low-coverage alerts for 10-15h and 16h+ stockout-exposure groups. It is not yet continuous production monitoring: live forecast/actual records must be appended with consistent identifiers and dates, and metrics can only be computed after actual outcomes mature.

Run: **Forecast Quality and Drift Monitoring**.

## 5. Conditional interval calibration by prior exposure

The quantile training pipeline now contains an experimental conditional split-conformal alternative to the original global interval adjustment.

- A prior seven-day maximum stockout-hours feature is computed from historical daily rows, shifted so the current target day's stock status is never used to select its interval.
- Validation residual scores are grouped using that prior-exposure feature.
- Groups with fewer than 1,000 validation rows fall back to the global adjustment.
- Other group adjustments are shrunk toward the global validation adjustment with a prior strength of 2,000 rows.
- Both global and conditional intervals are scored on the held-out evaluation rows; coverage and mean width are compared by contemporaneous evaluation exposure for diagnosis only.

This is a candidate calibration method, not a production promotion. A higher 16+ hour coverage rate is useful only if interval width remains operationally reasonable. The evaluation stratification is retrospective; the calibration decision itself uses only prior exposure context and validation residuals.

Run: **Train FreshRetailNet Quantile Forecasts**. Review `conditional_conformal_calibration` in the R2 quantile metrics and the conditional coverage/width comparison in the dashboard.

## 5B. Conformal radius sensitivity for under-covered stockout segments

The quantile training workflow now evaluates validation-fitted split-conformal radii at **80%, 85%, 90% and 95% nominal levels**. For every level, the radius is estimated from the chronological validation residuals only and then applied unchanged to the held-out evaluation predictions.

The report includes overall held-out coverage and interval width, plus post-hoc breakdowns by the contemporaneous evaluation stockout-exposure buckets. Target-day exposure is used only to diagnose subgroup coverage; it does not select the interval at prediction time. This experiment tests the coverage/width trade-off. It does not guarantee that widening the interval resolves temporal under-coverage, and the 16h+ bucket remains a release blocker for high-stockout service use until empirical evidence supports a usable interval.

The 9 December rerun produced the following held-out trade-off:

| Nominal level | Overall coverage | Overall width | 16h+ coverage | 16h+ width |
|---:|---:|---:|---:|---:|
| 80% | 77.28% | 1.210 | 42.89% | 1.457 |
| 85% | 82.27% | 1.310 | 50.69% | 1.539 |
| 90% | 87.66% | 1.451 | 63.86% | 1.647 |
| 95% | 93.51% | 1.713 | 78.67% | 1.846 |

The 95% validation setting materially raises coverage but is still below its nominal level in the 16h+ segment. It is not promoted as a 95% interval or service promise. See [quantile evaluation results](results/quantile_evaluation.md).


The workflow publishes `quantile-model-artifacts/calibration_level_sensitivity.csv`. Compare held-out coverage and width together; do not promote a wider interval based on coverage alone or tune against the held-out evaluation labels.

## 5A. Service-level optimizer: predicted versus empirical fill

The last verified **Service-Level Inventory Decision Optimization** workflow is [run #46145312984](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46145312984), completed on 28 November 2026. The optimizer implementation reads the separate **FreshRetailNet-LT** rolling-backtest population (freshretailnet-lt-segment-backtest-artifacts); these results must not be pooled with the original FreshRetailNet-50K point/quantile evaluation.

| Scenario | Requested fill | Theoretical expected fill | Empirical fill | Capacity-limited stores | Empirical target met |
|---|---:|---:|---:|---:|---|
| balanced_90pct | 90% | 94.17% | **79.63%** | 57 / 842 | No |
| constrained_90pct | 90% | 71.06% | **60.10%** | 842 / 842 | No |
| tight_95pct | 95% | 49.77% | **42.50%** | 842 / 842 | No |

The optimizer labelled 785 stores in the balanced scenario as expected to meet the target, but the aggregate empirical fill still failed the 90% target. The constrained scenarios were capacity-limited at every store. The requested or model-expected service level is not the realized fill rate. Do not describe these scenarios as meeting a 90% or 95% SLA.

A separate, newer FreshRetailNet-LT 70-day scenario workflow [#48277852176](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277852176) reported baseline versus calibrated-specialist fill rates of 90.50% vs 90.29% (1-day lead/1-day review), 88.38% vs 88.06% (3-day lead/1-day review), 84.58% vs 84.07% (7-day lead/1-day review), and 67.06% vs 66.69% (7-day lead/7-day review with capacity and pack-size constraints). The calibrated specialist did not improve fill in these scenarios. All results are simulations against observed-sales proxies under illustrative assumptions, not operational guarantees.

## 5C. Empirical demand-distribution challenger for the inventory MILP

The inventory engine now retains the moment-matched lognormal as its reference distribution and runs a separate **empirical-bootstrap candidate**. For each store-product series, the challenger uses the five prior, non-overlapping seven-day calibration-window protection-demand samples directly to estimate expected shortage, leftover and cycle service at each candidate stock level. The sample support is non-negative and recentered to the calibrated demand mean so the expected-fill denominator remains consistent.

The candidate is optimized under the same cost, pack, MOQ, storage and replenishment assumptions as the reference, then scored on the five later, disjoint seven-day windows. The output `inventory_optimizer_distribution_policy_comparison.csv` compares theoretical expected fill with later empirical fill, cycle service, capacity-limited stores and simulated cost for each scenario and distribution method.

Five samples per series give weak tail resolution. In the 9 December rerun, the empirical-bootstrap challenger reduced later fill in all three scenarios (balanced 79.41% vs 79.66%; constrained 59.84% vs 60.07%; tight 41.94% vs 42.48%). Costs fell in the two constrained scenarios but service also worsened, so the challenger was not promoted. The lognormal remains the reference. The population is FreshRetailNet-LT and remains separate from FreshRetailNet-50K. See [inventory optimizer backtest results](results/inventory_optimizer_backtest.md).

## 6. Later untouched evaluation

The original FreshRetailNet-50K benchmark evaluation ends on 2024-07-02. As of 9 December 2026, no successful Later Untouched Holdout Readiness Gate result or later-holdout model score is published. A separately sourced raw/later_holdout.parquet snapshot is still required; the fail-closed gate requires at least 14 strictly later, contiguous dates, no duplicate store-product-day rows and at least 95% of the benchmark series population. The gate only validates data readiness; it does not score models. FreshRetailNet-LT is a different dataset population and cannot substitute for this holdout.

See [Later Untouched Holdout Readiness](LATER_HOLDOUT_READINESS.md). Do not recycle dates already used in the existing benchmark as a later test.

## API and dashboard

After the workflows publish their outputs, the dashboard exposes:
- Forecast monitoring, daily metrics, drift and alerts
- Demand-censoring sensitivity by stockout exposure
- Inventory scenario fill-rate versus simulated-cost comparisons

API routes:
- /api/v1/monitoring/forecast-quality
- /api/v1/monitoring/forecast-quality/daily
- /api/v1/monitoring/forecast-quality/drift
- /api/v1/monitoring/forecast-quality/calibration-sensitivity
- /api/v1/inventory/optimizer/distribution-policies
- /api/v1/demand-censoring/sensitivity
- /api/v1/demand-censoring/sensitivity/buckets
- /api/v1/inventory/scenarios
- /api/v1/inventory/scenarios/comparison

## Validation before promotion

Do not promote a challenger or operational policy solely because a pooled metric improves. Review fold-level consistency, interval performance by exposure, the censoring assumptions and inventory costs under retailer-provided constraints. Preserve a later untouched period for final confirmation and retain data snapshot, commit, configuration and workflow identifiers with each published report.
