# Evidence status and completion gates

**As of:** 9 December 2026  
**Repository:** Harshithpatali/freshretailnet-demand-intelligence  
**Model/API release commit tested by the successful training and Render deployment:** 43e814ba8a986d075103b9ef6847df3807fe7f03
**Evidence documentation commits on main:** README e55a06c, validation guide d001218, external decision report d012da1, consolidated status 1acca98.

A successful workflow means the job ran and artifacts were published. It does not mean the model met a calibration target, the optimizer met an SLA, a later holdout exists, or a public application passed an HTTP smoke test.

## 1. Current status

| Area | Latest evidence | Status |
|---|---|---|
| Forecast-time feature contract and point model | Feature-contract v1 passed; held-out WAPE 35.23% vs 41.83% seasonal-naive | Completed for current benchmark |
| Prediction intervals | 77.28% calibrated coverage vs 80% nominal; 16h+ stockout bucket 42.89% | **Not adequate for high-stockout use** |
| Service-level optimization | Last 90% target scenario achieved 79.63% empirical fill; constrained scenarios materially lower | **Target not met; external cohort** |
| Later untouched original-cohort holdout | No gate pass or score published; later snapshot still required | **Blocked** |
| Render deployment | Live on merged main commit after redeploy; process startup succeeded | Deployment completed |
| Public API / Streamlit smoke test | No independent HTTP response captured from this environment | **Not verified end to end** |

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

## 4. Service levels: expected fill is not empirical fill

The last verified service-level optimizer run is [#46145312984](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46145312984), completed on 28 November 2026. Its source code and manifest identify its input as the **separate FreshRetailNet-LT population** (source prefix freshretailnet-lt-segment-backtest-artifacts). It is not the original FreshRetailNet-50K population used for the point and interval results above.

| Scenario | Target | Theoretical expected fill | Empirical fill | Capacity-limited stores | Empirical target met |
|---|---:|---:|---:|---:|---|
| balanced_90pct | 90% | 94.17% | **79.63%** | 57 / 842 | No |
| constrained_90pct | 90% | 71.06% | **60.10%** | 842 / 842 | No |
| tight_95pct | 95% | 49.77% | **42.50%** | 842 / 842 | No |

The balanced scenario estimated 785 stores as expected to meet the target, but aggregate empirical fill was only 79.63%. The constrained scenarios were capacity-limited across all 842 stores. The optimizer executed and published artifacts; its requested or theoretical service targets were **not** empirically attained.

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

Render service `freshretailnet-demand-intelligence` is configured for branch `main` with auto-deploy enabled. The current API deployment is live:

- Deployment ID: `dep-dccj4b3rjlhs73819fug`
- Code commit: `40f1a68728b58a69263f7ba2e8776feaf85fc91d`
- Started: 9 December 2026 10:49:16 UTC
- Finished/live: 9 December 2026 10:50:13 UTC
- Build and deploy events: succeeded
- Uvicorn started and FastAPI startup completed
- Render runtime logs show HTTP 200 for `GET /`, `GET /health`, `GET /ready` and `GET /api/v1/overview`

The Live API and dashboard smoke workflow [#48285046087](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48285046087) successfully verified API liveness, R2 readiness, and availability of both point-forecast and quantile artifacts through the deployed API. The API/dashboard quality workflow [#48285046026](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48285046026) also passed Python compilation, Ruff and the offline test suite.

The first Streamlit probe used plain `curl` and failed with an infinite redirect chain (50 redirects). This is not conclusive evidence that the browser app is broken: Streamlit Community Cloud has a documented issue where non-browser clients can loop through its authentication/session flow because they cannot execute JavaScript or maintain browser cookies ([Streamlit issue #15369](https://github.com/streamlit/streamlit/issues/15369)). The workflow now uses Chromium to verify the rendered dashboard, its API readiness message and an API-backed forecast metric. The initial curl result remains a failed non-browser probe, not a passed dashboard test. The first Chromium diagnostic revealed the specific issue: Streamlit Community Cloud returned its sleep screen, with the message 'This app has gone to sleep due to inactivity.' The dashboard itself was not rendering because its free hosted app had been suspended for inactivity. The live smoke workflow now detects that screen, clicks the documented wake-up control, waits for the Streamlit container to render, then verifies the dashboard hero, API readiness message and API-backed forecast metric. The Chromium rerun identified the inactive Streamlit sleep screen. The smoke workflow now detects that state, clicks the wake-up control and checks the dashboard DOM and API-backed overview. The live smoke workflow is kept as a manual dispatch because GitHub rejected the recent event-triggered workflow attempts before creating a job. Its Chromium wake-up test is present, but must be explicitly dispatched to obtain a fresh result. The latest quality run [#48290878711](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48290878711) passed compilation, Ruff and offline tests. A fresh browser smoke result is still pending.**

Render's `healthCheckPath` remains unset; the repeatable smoke workflow checks liveness and readiness explicitly. The API and Streamlit deployment links are [Render API](https://freshretailnet-demand-intelligence.onrender.com) and [Streamlit dashboard](https://freshretailnet-demand-intelligence-v1.streamlit.app/).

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
4. **Deployment:** capture external HTTP success responses for API /health, /ready, at least one data endpoint and a successful Streamlit page/data flow.
5. **Documentation:** keep README, reports, R2 manifests and workflow links synchronized to the same commit, source population and metrics.

No further model families are required unless a specific failure above points to a necessary diagnostic experiment.
