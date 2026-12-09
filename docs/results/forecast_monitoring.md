# Forecast quality and interval monitoring

**Main-branch run:** [Forecast Quality and Stockout-Segment Coverage Monitoring #48277851153](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851153)  
**Model/workflow commit:** 43e814ba8a986d075103b9ef6847df3807fe7f03  
**Generated:** 9 December 2026  
**Evaluation window:** 2024-06-26 to 2024-07-02  
**Evaluation rows:** 350,000  
**Feature contract:** 2026-12-09-v1

## Overall quantile-monitor results

| Metric | Result |
|---|---:|
| P50 WAPE | 35.3216% |
| P50 signed bias | -2.1123% |
| Raw P10–P90 coverage | 73.9463% |
| Raw mean interval width | 1.15824 |
| Calibrated P10–P90 coverage | **77.2843%** |
| Calibrated mean interval width | **1.20996** |
| Nominal interval coverage | 80.0000% |
| Raw quantile crossing rate | 0.0511% |
| Alert count | 3 |

The calibrated interval remained **2.72 percentage points below** its nominal 80% target. The monitor emitted three warnings: global interval coverage below 80%, 10–15h exposure coverage below its 75% segment alert floor, and 16h+ exposure coverage below the 75% segment alert floor.

The P50 signed bias above is from the quantile model's median output and uses (P50 forecast − observed sales) / observed sales. It is not the same forecast output as the separate LightGBM point model, whose latest held-out bias is +2.11%.

## Calibrated coverage and width by contemporaneous stockout exposure

| Exposure bucket | Rows | Calibrated coverage | Mean interval width | Alert |
|---|---:|---:|---:|---|
| 0 hours | 206,562 | 79.59% | 1.20755 | No |
| 1–2 hours | 21,019 | 76.01% | 1.25521 | No |
| 3–5 hours | 42,823 | 77.53% | 1.22083 | No |
| 6–9 hours | 38,841 | 79.75% | 1.17124 | No |
| 10–15 hours | 28,214 | 72.85% | 1.12071 | Yes |
| 16+ hours | 12,541 | **42.89%** | **1.45727** | **Yes** |

The 16h+ bucket remains materially under-covered despite having the widest mean interval. The prior-exposure conditional and risk-conditioned candidates reached only 43.21% and 43.56% coverage in this same retrospective group, so neither is promoted.

Exposure buckets use contemporaneous evaluation stockout hours for post-hoc diagnosis. They are not target-day predictors and do not establish that stockout exposure causes the coverage difference.

## Thresholds and interpretation

- Global calibrated-coverage alert floor: 80%.
- Stockout-segment coverage alert floor: 75%.
- Minimum segment rows for alerts: 100.
- Absolute P50 bias alert: 5%.
- Raw quantile-crossing alert: 0.5%.

The run's 16h+ crossing rate is higher than the pooled rate; this is another reason not to treat its interval as decision-grade for high-stockout cases. The global and subgroup coverage figures are retrospective estimates on a seven-date evaluation period, not a future guarantee.

## Distribution-shift diagnostics

PSI compares the first and second chronological halves of the seven-day evaluation window. It is a short-window retrospective comparison, not a validated train-versus-live drift assessment. PSI thresholds are operational heuristics.

## Limitations

- This is batch monitoring of a held-out artifact, not a continuous production stream.
- Error and interval metrics require actual outcomes to mature.
- The target is globally normalized observed sales and may be censored by stockouts.
- The evaluation spans seven dates; 350,000 store-product rows do not constitute 350,000 independent temporal observations.
- The current interval does not achieve nominal 80% held-out coverage and performs especially poorly in the 16h+ group.
- This report does not establish operational service levels or financial impact.

Artifacts are published under the private R2 prefix monitoring/forecast-quality/ with a run-specific immutable copy.
