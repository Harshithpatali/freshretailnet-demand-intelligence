# Quantile forecast and interval evaluation

> **Current headline:** see the final section, **Feature-contract v1 rerun — 9 December 2026**, linked to main-branch run #48277851374. The earlier run and coverage tables in this file are retained as historical pre-contract experiment records and must not be presented as the current result.

## Evaluation setup

| Field | Value |
|---|---|
| Target | Observed daily `sale_amount` |
| Quantiles | P10, P50, P90 |
| Nominal P10–P90 interval coverage | 80% |
| Training rows | 3,450,000 |
| Validation rows | 700,000 |
| Evaluation rows | 350,000 |
| Validation dates | 2024-06-12 to 2024-06-25 |
| Evaluation dates | 2024-06-26 to 2024-07-02 |
| Workflow | [Train FreshRetailNet Quantile Forecasts](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/45936386460) |
| Workflow commit | `2a3dbe8` |

## Evaluation metrics

| Metric | Validation | Held-out evaluation |
|---|---:|---:|
| P10 pinball loss | 0.07331 | 0.08172 |
| P50 pinball loss | 0.17359 | 0.19679 |
| P90 pinball loss | 0.08565 | 0.09894 |
| P10–P90 coverage before conformal adjustment | 75.42% | 73.05% |
| Mean interval width before adjustment | 1.00346 | 1.04023 |
| Quantile crossing rate | 0.1134% | 0.1246% |
| Median MAE | 0.34717 | 0.39358 |
| Median WAPE | 30.80% | 32.99% |

## Split-conformal adjustment

The conformal adjustment was estimated on the prior validation period and then applied unchanged to the held-out evaluation period.

| Metric | Validation calibrated interval | Held-out calibrated interval |
|---|---:|---:|
| Coverage | 80.00% | 77.46% |
| Mean interval width | 1.07092 | 1.10751 |
| Nominal coverage | 80.00% | 80.00% |

The calibrated evaluation coverage is 2.54 percentage points below nominal. Calibration achieved nominal coverage on validation but did not fully maintain it on the later evaluation period. This is evidence of temporal distribution shift or calibration instability, not a result to hide.

## Held-out coverage by stockout-exposure stratum

| Exposure bucket | Rows | Calibrated coverage |
|---|---:|---:|
| 0 hours | 206,562 | 80.32% |
| 1–2 hours | 21,019 | 74.48% |
| 3–5 hours | 42,823 | 75.15% |
| 6–9 hours | 38,841 | 80.19% |
| 10–15 hours | 28,214 | 75.31% |
| 16+ hours | 12,541 | 39.64% |

Coverage varies materially by exposure bucket, with particularly low coverage in the 16+ hour group. These are descriptive strata; they do not establish that stockout exposure causes the coverage differences. Confirm status encoding and interpretation against the dataset documentation.

## Interpretation and limitations

- Do not describe the interval as achieving 80% future coverage: held-out coverage was 77.46%.
- The evaluation window spans seven dates. Row count is large, but temporal evidence remains limited.
- The target is observed sales, not guaranteed unconstrained demand.
- Monitor coverage by date and relevant segment; consider rolling recalibration and a later untouched evaluation period.
- Interval width is expressed in the target's observed-sales units.

Raw predictions and model files remain in private R2. This report publishes aggregate metrics only.


## Subsequent experiment: prior-exposure conditional calibration

A subsequent quantile training run added shifted stockout-exposure context and tested group-specific split-conformal adjustments. The method uses the maximum stockout-hours count during the preceding seven days, estimates adjustments from validation residuals only, and shrinks small/unstable groups toward the global adjustment.

Workflow: [Train FreshRetailNet Quantile Forecasts #46130544925](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46130544925).

| Actual evaluation-day exposure | Rows | Global calibrated coverage | Conditional coverage | Global mean width | Conditional mean width |
|---|---:|---:|---:|---:|---:|
| 0 hours | 206,562 | 80.48% | 80.40% | 1.10987 | 1.10818 |
| 1–2 hours | 21,019 | 74.60% | 74.67% | 1.15197 | 1.15269 |
| 3–5 hours | 42,823 | 75.42% | 75.52% | 1.11443 | 1.11588 |
| 6–9 hours | 38,841 | 80.18% | 80.26% | 1.07727 | 1.07897 |
| 10–15 hours | 28,214 | 74.94% | 74.95% | 1.05585 | 1.05701 |
| 16+ hours | 12,541 | 42.66% | **41.62%** | 1.36076 | 1.35691 |

Overall, the conditional interval achieved 77.61% evaluation coverage with mean width 1.11334. It did not fix the high-exposure problem: for 16+ actual stockout hours, coverage decreased by about 1.04 percentage points and mean width became slightly narrower. The candidate is **not promoted**; the global interval remains the reference.

This result supersedes neither the original quantile benchmark nor the seven-day exposure-stratum table above: it is a separate later model-training run with added lagged exposure features. See the [conditional calibration report](conditional_interval_calibration.md) for methodology, validation adjustments and limitations.


## Feature-contract v1 rerun — 9 December 2026

**Workflow:** [Train FreshRetailNet Quantile Forecasts #48269725531](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851374)  
**Commit:** `43e814ba8a986d075103b9ef6847df3807fe7f03`  
**Feature contract:** `2026-12-09-v1`  
**Status:** training and artifact publication succeeded; feature availability audit passed.

The point and quantile pipelines now use the same approved static/calendar/history feature contract. The quantile models additionally use prior-only stockout history (`stockout_hours_lag_1`, `stockout_hours_roll_max_7)). Target-day discount, realized weather, holiday/activity fields, hourly sales and current stock observations are not predictors.

### Rerun metrics

| Metric | Validation | Held-out evaluation |
|---|---:|---:|
| P10 pinball loss | 0.07588 | 0.08594 |
| P50 pinball loss | 0.18019 | 0.21070 |
| P90 pinball loss | 0.08918 | 0.10549 |
| Raw P10–P90 coverage | 76.46% | 73.95% |
| Raw mean interval width | 1.07486 | 1.15824 |
| Quantile crossing rate | 0.0551% | 0.0511% |
| Median MAE | 0.36038 | 0.42141 |
| Median WAPE | 31.98% | 35.32% |

The split-conformal adjustment achieved 80.00% coverage on validation and **77.28% on the held-out evaluation**, with mean interval width 1.20996. The interval therefore remains 2.72 percentage points below its 80% nominal target.

### Coverage by observed stockout exposure

| Evaluation-day exposure | Rows | Global calibrated coverage | Prior-exposure conditional | Predicted-risk conditioned |
|---|---:|---:|---:|---:|
| 0 hours | 206,562 | 79.59% | 79.53% | 79.49% |
| 1–2 hours | 21,019 | 76.01% | 76.01% | 76.05% |
| 3–5 hours | 42,823 | 77.53% | 77.57% | 77.58% |
| 6–9 hours | 38,841 | 79.75% | 79.73% | 79.73% |
| 10–15 hours | 28,214 | 72.85% | 72.91% | 72.87% |
| 16+ hours | 12,541 | **42.89%** | **43.21%** | **43.56%** |

The conditional and risk-conditioned variants improve high-exposure coverage only marginally. Neither approaches the nominal target, and neither is promoted. The risk model does rank high-exposure cases: the actual 16+ exposure rate rises to 23.51% in its highest predicted-risk decile. However, the risk-conditioned interval still covers only 75.20% in that decile, and the retrospectively identified 16+ exposure group remains materially under-covered.

### Decision

- Keep the quantile models as experimental uncertainty estimates, not as an 80% service-level guarantee.
- Do not use P90 as a production replenishment promise for high-stockout-exposure series.
- Investigate whether the observed-sales target and stockout censoring are driving the high-exposure failure; do not relabel imputed lost-sales scenarios as ground truth.
- Preserve the seven-day evaluation limitation and obtain a later untouched temporal period before any promotion decision.

The target remains globally normalized observed sales, not guaranteed unconstrained demand. Evaluation-day stockout exposure is used only for post-hoc coverage diagnostics; calibration selection uses prior-only history or predicted risk.


## Conformal radius sensitivity — validation-only fit (9 December 2026)

**Workflow:** [Train FreshRetailNet Quantile Forecasts #48314047196](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48314047196)  
**Code commit:** `799acab799d656df4af653e693d73e0365271be4`  
**Output:** `quantile-model-artifacts/calibration_level_sensitivity.csv`

To test whether a more conservative interval can reduce under-coverage, conformal radii were fitted on the chronological validation window at nominal levels of 80%, 85%, 90% and 95%. Each radius was then applied unchanged to the same held-out evaluation predictions. Evaluation-day stockout exposure was used only for retrospective subgroup reporting; it did not select or fit the intervals.

| Nominal coverage | Overall held-out coverage | Overall mean width | 16h+ held-out coverage | 16h+ mean width |
|---:|---:|---:|---:|---:|
| 80% | 77.28% | 1.210 | 42.89% | 1.457 |
| 85% | 82.27% | 1.310 | 50.69% | 1.539 |
| 90% | 87.66% | 1.451 | 63.86% | 1.647 |
| 95% | 93.51% | 1.713 | 78.67% | 1.846 |

The 16h+ group contains 12,541 evaluation rows. Wider radii improve coverage monotonically, but even a 95% validation target yields only 78.67% held-out coverage in that group. The overall coverage at the 95% setting is 93.51%, but the mean interval is 42% wider than the 80% setting (1.713 vs 1.210). This is a clear coverage/width trade-off rather than a calibration fix.

**Decision:** retain the 80% interval as the baseline diagnostic; show the 85/90/95% sensitivity as an explicitly wider uncertainty alternative, not as a promoted forecast or service guarantee. No setting currently achieves reliable high-stockout coverage. Do not present 95%-nominal intervals as 95% achieved coverage, and do not use them as a replenishment promise.

