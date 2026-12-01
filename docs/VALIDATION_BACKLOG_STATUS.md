# Validation and promotion backlog: implementation status

This page distinguishes implemented diagnostics from evidence that is still unavailable. A script or passing CI job is not equivalent to model validation or production approval.

| Priority | Area | Current implementation | Evidence still required |
|---|---|---|---|
| 1 | Later untouched holdout | A fail-closed readiness gate validates a separately supplied later snapshot, strict date separation, continuity, schema, duplicates and series coverage. | The published source data ends on 2024-07-02. No qualifying later snapshot or frozen-model score is currently published. Upload a separately sourced later snapshot before any promotion decision. |
| 2 | Stockout-censored demand | A training-only, in-stock hourly-rate sensitivity diagnostic reports lower/central/upper scenarios and fallback usage. | This is an assumption-driven sensitivity proxy, not a validated reconstruction of latent demand. Validate against an independent availability/demand source or a defensible quasi-experimental/structural method before using it as a target or business-impact estimate. |
| 3 | Quantile coverage | Split conformal, lagged-exposure conditional calibration, predicted-risk-conditioned calibration, and daily/exposure monitoring are implemented. | Published P10–P90 coverage is 77.46% against an 80% nominal target. Re-run the updated monitoring workflow and assess longer temporal windows and adequately sized exposure groups. No calibration candidate is automatically promoted. |
| 4 | Forecast-time feature availability | Point and quantile training now exclude dataset-supplied `holiday_flag` and `activity_flag` unless a timestamped publication contract is established. Lagged sales/stock features and deterministic calendar transforms remain available. | Confirm all remaining static metadata and operational feeds against the intended issuance cutoff. The audit documents the two known future-date flags; it is not proof of an external feed SLA. |
| 5 | Inventory stress testing | Scenario backtests vary lead time, review cycle, capacity, order caps, MOQ, pack size and shortage penalty. | The existing seven-day evaluation window cannot assess seven-day lead-time replenishment: arrivals fall outside the scoring horizon. A later holdout of at least 14 contiguous days and retailer-specific constraints/costs are required. |
| 6 | Report and artifact provenance | Shared provenance helpers hash input snapshots and record code commit, run ID, evaluation dates and configuration. Monitoring and inventory reports use immutable run-scoped copies. Point and quantile model training now publish manifests and immutable copies as well. | Re-run the training workflows after these changes and inspect the newly published manifests. Historical stable aliases are not retroactively versioned. |
| 7 | Deployed performance | A manual workflow now measures first-request and repeat API latency, initial Streamlit document response, HTTP payload sizes and actual R2 object sizes. | The new benchmark has not yet been run. Streamlit HTTP timing does not measure browser-side chart rendering; use a browser-based trace for that. Results must be collected against the live services and reviewed for cold starts and artifact size effects. |

## Promotion policy

Do not promote a model based only on the existing 2024-06-26 to 2024-07-02 evaluation results. Keep the current model and challenger frozen, validate a separately sourced later period once, and record all model, data, feature and calibration versions. If the later snapshot is unavailable, record the promotion gate as blocked rather than substituting a random split or synthetic dates.

## Relevant workflows and reports

- [Later untouched holdout readiness workflow](../.github/workflows/later-holdout-readiness.yml)
- [Demand censoring sensitivity workflow](../.github/workflows/demand-censoring-sensitivity.yml)
- [Forecast monitoring workflow](../.github/workflows/forecast-monitoring.yml)
- [Inventory scenario backtest workflow](../.github/workflows/inventory-scenario-backtest.yml)
- [Deployed performance benchmark workflow](../.github/workflows/deployed-performance-benchmark.yml)
- [Later holdout requirements](LATER_HOLDOUT_READINESS.md)
- [Deployed performance benchmark methodology](DEPLOYED_PERFORMANCE_BENCHMARK.md)
