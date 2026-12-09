# Evidence status and completion gates

**As of:** 9 December 2026  
**Repository:** Harshithpatali/freshretailnet-demand-intelligence  
**Evidence source:** current main-branch artifacts and the linked, provenance-tagged workflow runs below  
**Primary point-model baseline commit:** `43e814ba8a986d075103b9ef6847df3807fe7f03`  
**Quantile sensitivity run:** [#48314047196](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48314047196)  
**Inventory distribution comparison run:** [#48314363755](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48314363755)

A green workflow establishes only the checks implemented in that workflow. It does not mean the model met a calibration target, the optimizer met a service-level target, an untouched later holdout exists, or every Streamlit interaction passed browser automation.

## 1. Current status

| Area | Latest evidence | Status |
|---|---|---|
| Forecast-time feature contract and point model | Feature-contract v1 passed; held-out WAPE 35.23% vs 41.83% seasonal-naive | Completed for current benchmark |
| Prediction intervals | P80: 77.28% overall / 42.89% in 16h+; P95 sensitivity: 93.51% overall / 78.67% in 16h+ | **Improved by widening; still not reliable for high-stockout use** |
| Service-level optimization | Latest FreshRetailNet-LT rerun: 79.66%, 60.07%, 42.48% empirical fill for balanced 90%, constrained 90%, tight 95%; empirical distribution challenger performed slightly worse | **Targets not met; no challenger promoted** |
| Later untouched original-cohort holdout | No gate pass or score published; later snapshot still required | **Blocked** |
| Render deployment | Live on merged main commit after redeploy; process startup succeeded | Deployment completed |
| Public API / Streamlit dashboard | API/R2 checks pass; owner-captured dashboard screenshot shows the app rendered and API readiness displayed; headless browser probe remains inconclusive | **Dashboard visibly running; automated full-page verification incomplete** |

## 2. Original FreshRetailNet-50K point forecast

Main-branch training run [#48277851157](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851157) completed successfully, passed feature contract 2026-12-09-v1 and published its model manifest and evaluation predictions.

**Held-out dates:** 26 June–2 July 2024  
**Held-out rows:** 350,000

| Metric | LightGBM | Seasonal-naive lag-7 |
|---|---:|---:|
| MAE | 0.42037 | 0.49907 |
| RMSE | 0.72131 | 0.83582 |
| WAPE | 35.234% | 41.831% |
| Signed bias | +2.111% | +0.277% |

The model reduced held-out MAE by 15.8%, RMSE by 13.7% and WAPE by 15.8% versus the seasonal-naive benchmark. The target is globally normalized **observed sales** (sale_amount), not raw units, revenue, profit or uncensored latent demand. Stockouts can censor observed sales.

## 3. Original-cohort quantile uncertainty

Main-branch quantile run [#48277851374](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851374) completed successfully. The feature contract passed and quantile models, calibration metrics and manifests were published.

| Interval | Validation coverage | Held-out coverage | Mean held-out width |
|---|---:|---:|---:|
| Raw P10–P90 | — | 73.946% | 1.15824 |
| Global split-conformal P10–P90 | 80.000% | **77.284%** | **1.20996** |

The held-out nominal coverage is 80%; observed coverage of 77.28% is below target. Monitoring run [#48277851153](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851153) emitted global and segment coverage alerts.

### Calibrated coverage by contemporaneous stockout exposure

| Stockout exposure | Calibrated coverage | Mean interval width |
|---|---:|---:|
| 0h | 79.59% | 1.20755 |
| 1–2h | 76.01% | 1.25521 |
| 3–5h | 77.53% | 1.22083 |
| 6–9h | 79.75% | 1.17124 |
| 10–15h | 72.85% | 1.12071 |
| 16h+ | **42.89%** | **1.45727** |

The 16h+ bucket contains **12,541 rows**. The conditional prior-exposure interval and predicted-risk-conditioned interval also remain weak in this bucket: 43.21% and 43.56% coverage respectively. These experimental methods are not promoted. The current interval should not be presented as an 80% service guarantee, especially for high-stockout observations.

The exposure buckets use contemporaneous evaluation stockout hours for retrospective diagnosis only. They are not predictor features and do not establish a causal stockout effect.

### Validation-fitted interval-width sensitivity

Workflow [#48314047196](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48314047196) evaluated 80/85/90/95% split-conformal nominal levels. Radii were fitted using chronological validation residuals only and applied unchanged to held-out evaluation predictions. The sensitivity output is published at `quantile-model-artifacts/calibration_level_sensitivity.csv`.

| Nominal level | Overall held-out coverage | Overall mean width | 16h+ coverage | 16h+ mean width |
|---:|---:|---:|---:|---:|
| 80% | 77.28% | 1.210 | 42.89% | 1.457 |
| 85% | 82.27% | 1.310 | 50.69% | 1.539 |
| 90% | 87.66% | 1.451 | 63.86% | 1.647 |
| 95% | 93.51% | 1.713 | 78.67% | 1.846 |

Widening improves the difficult segment but does not close the gap: even the 95% validation target covers 78.67% of 16h+ evaluation rows. It also increases overall mean width from 1.210 to 1.713. These are sensitivity results, not a promoted 95% interval or a high-stockout service guarantee.


## 4. Service levels: expected fill is not empirical fill

The last verified service-level optimizer run is [#46145312984](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46145312984), completed on 28 November 2026. Its source code and manifest identify its input as the **separate FreshRetailNet-LT population** (source prefix freshretailnet-lt-segment-backtest-artifacts). It is not the original FreshRetailNet-50K population used for the point and interval results above.

| Scenario | Target | Theoretical expected fill | Empirical fill | Capacity-limited stores | Empirical target met |
|---|---:|---:|---:|---:|---|
| balanced_90pct | 90% | 94.17% | **79.63%** | 57 / 842 | No |
| constrained_90pct | 90% | 71.06% | **60.10%** | 842 / 842 | No |
| tight_95pct | 95% | 49.77% | **42.50%** | 842 / 842 | No |

The balanced scenario estimated 785 stores as expected to meet the target, but aggregate empirical fill was only 79.63%. The constrained scenarios were capacity-limited across all 842 stores. The optimizer executed and published artifacts; its requested or theoretical service targets were **not** empirically attained.

### Empirical versus lognormal distribution challenger

The newer [optimizer rerun #48314363755](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48314363755) compared the lognormal reference against an empirical-bootstrap challenger, using five earlier seven-day calibration blocks and five later evaluation blocks per series. The new comparison artifact is `inventory-optimizer-artifacts/inventory_optimizer_distribution_policy_comparison.csv`.

| Scenario | Lognormal later fill | Empirical-bootstrap later fill | Lognormal cost | Empirical-bootstrap cost |
|---|---:|---:|---:|---:|
| balanced_90pct | 79.66% | 79.41% | 134,796 | 135,578 |
| constrained_90pct | 60.07% | 59.84% | 195,983 | 193,004 |
| tight_95pct | 42.48% | 41.94% | 247,622 | 237,891 |

The empirical-bootstrap alternative reduced simulated cost in the two constrained scenarios but lowered later empirical fill in all three. It also increased the balanced scenario's capacity-limited store count from 60 to 107. **No service target was achieved and the challenger was not promoted.** The lognormal remains the reference; the new candidate is retained as a rejected experiment. See [inventory optimizer backtest](results/inventory_optimizer_backtest.md).


A separate 70-day FreshRetailNet-LT simulation [#48277852176](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277852176) completed successfully. Baseline versus calibrated-specialist fill rates were:

| Scenario | Baseline fill | Calibrated specialist fill |
|---|---:|---:|
| 1-day lead / 1-day review | 90.50% | 90.29% |
| 3-day lead / 1-day review | 88.38% | 88.06% |
| 7-day lead / 1-day review | 84.58% | 84.07% |
| 7-day lead / 7-day review, 14-day capacity, pack size 6 | 67.06% | 66.69% |

Calibration did not improve fill in these simulations. The constrained 7-day/7-day case achieved about 67% fill, not a 90% service level. These are simulations on the external FreshRetailNet-LT cohort using observed-sales proxies and illustrative assumptions, not live retail SLAs or measured savings.

## 5. Later untouched evaluation: blocked by data provenance

The original FreshRetailNet-50K held-out evaluation ends on **2 July 2024**. The repository requires a separately sourced daily Parquet snapshot at raw/later_holdout.parquet, strictly later than that date, with at least 14 contiguous dates, no duplicate store-product-day records and at least 95% of the original benchmark series population. The readiness gate also checks 24 hourly sales/status slots and reconciliation constraints.

No successful Later Untouched Holdout Readiness Gate result or later-holdout model score is published as of this review. The gate is manual and intentionally fails closed if the required R2 object is absent. FreshRetailNet-LT is a separate population and is **not** a substitute.

This is an external data/provenance dependency. Do not create synthetic future records or reuse benchmark evaluation dates to make the gate pass.

## 6. Deployment state and verification limits

### Render API: operational

Render service `freshretailnet-demand-intelligence` is configured for branch `main` and is live on API code commit `40f1a68728b58a69263f7ba2e8776feaf85fc91d`.

- Deployment ID: `dep-dccj4b3rjlhs73819fug`
- Started: 9 December 2026 10:49:16 UTC
- Finished/live: 9 December 2026 10:50:13 UTC
- Render build and deploy events: succeeded
- Uvicorn startup completed
- Runtime logs show HTTP 200 for `/`, `/health`, `/ready`, `/api/v1/overview`, `/api/v1/dataset-eda` and `/api/v1/sql-eda`

The live API smoke run [#48316581112](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48316581112) passed liveness, R2 readiness, point/quantile artifact availability, validation-fitted calibration-sensitivity retrieval and the lognormal/empirical inventory policy comparison endpoints. Its best-effort headless Streamlit browser diagnostic is still running; that check is non-blocking because the runner previously received a blank Streamlit shell despite the owner-visible working dashboard. The earlier API-only check [#48302855504](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48302855504) also passed.

### Streamlit dashboard: visibly running; automation limitation documented

The public dashboard is [freshretailnet-demand-intelligence-v1.streamlit.app](https://freshretailnet-demand-intelligence-v1.streamlit.app/).

An owner-captured browser screenshot on **9 December 2026** shows the actual Streamlit application rendered, including:
- the project workspace header and “From demand signals to better decisions” hero;
- the original dataset exploration section and its summary metrics;
- the visible status line **“API readiness: ready · R2 reachable”**.

This is direct visual evidence that the dashboard loaded in a normal browser. It supersedes the earlier wording that said the dashboard itself was unverified.

The GitHub Actions headless browser diagnostic [run #48302855504](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48302855504) received HTTP 200 and the expected Streamlit page title, but Chromium observed an empty visible body and did not find the Streamlit app container. It recorded no page-level JavaScript exceptions; the diagnostic bundle is available as the [Streamlit browser diagnostics artifact](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48302855504/artifacts/16284447417). This indicates that the headless runner could not verify the page, not that the owner-visible dashboard was broken.

The browser probe is therefore retained as a **non-blocking diagnostic**, while API liveness, R2 readiness and artifact availability remain required smoke checks. Full automated interaction coverage across every dashboard page is still a separate quality task; the screenshot verifies the rendered main workspace and readiness state, not every interactive control.

Links: [Render API](https://freshretailnet-demand-intelligence.onrender.com) · [API docs](https://freshretailnet-demand-intelligence.onrender.com/docs) · [Streamlit dashboard](https://freshretailnet-demand-intelligence-v1.streamlit.app/) · [Live smoke workflow](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/workflows/deployment-smoke-check.yml).

## 7. Main-branch workflow evidence

The following workflows on merge commit 43e814ba completed successfully on 9 December 2026:

- [API and dashboard quality checks #48277851163](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851163) — Python compile, Ruff and offline API/forecast tests.
- [Point model training #48277851157](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851157).
- [Quantile model training #48277851374](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851374).
- [Forecast monitoring #48277851153](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277851153).
- [FreshRetailNet-LT external temporal and inventory validation #48277852176](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48277852176).

A successful workflow means code executed and artifacts were published. It does not change the failed coverage/SLA outcomes above.

## 8. Remaining gates before calling the evidence complete

1. **Uncertainty:** retain the documented 16h+ coverage failure; do not claim current intervals are calibrated for high-stockout use.
2. **Service level:** reconcile or redesign decision assumptions on a frozen, identified cohort; report empirical fill beside predicted fill by segment and aggregate.
3. **Later evaluation:** obtain and provenance-document a qualifying later snapshot from the original FreshRetailNet-50K population; run readiness, freeze the model artifacts and score once.
4. **Deployment:** API liveness/readiness, R2 access and published artifacts are verified; the dashboard's main workspace is visible in an owner screenshot. Expand automated browser interaction coverage across dashboard pages when the headless runner can observe the Streamlit DOM.
5. **Documentation:** keep README, reports, R2 manifests and workflow links synchronized to the same commit, source population and metrics.

No further model families are required unless a specific failure above points to a necessary diagnostic experiment.
