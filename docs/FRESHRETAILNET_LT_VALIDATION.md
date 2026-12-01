# FreshRetailNet-LT external temporal validation

This is an external, later-dated evaluation population added to complement the original FreshRetailNet-50K benchmark. It is **not the same cohort** as the 50,000-series original project data, and its metrics must not be pooled with or directly compared as if the population were identical.

## Pinned source and verified ingestion

Source: [Dingdong-Inc/FreshRetailNet-LT](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT)  
Pinned revision: `01c3bb306415e09d3ccd2fe762f33eb3aeb2affd`  
License: CC BY 4.0  
R2 ingestion manifest: `external/freshretailnet-lt/v1.0/ingestion_manifest.json`

The ingestion workflow verified file checksums and R2 uploads:

| Split | Rows | Store-product series | Dates |
|---|---:|---:|---|
| Train | 7,869,549 | 22,939 | 2023-06-05 to 2025-07-13 |
| Official labeled evaluation | 70,000 | 10,000 | 2025-07-14 to 2025-07-20 |

The evaluation split is chronological and strictly later than the training split. The source's official labeled test spans seven days; that alone is too short to assess a seven-day replenishment cycle after arrival.

## Verified source data and compatibility audit

The pinned public source has the same 19 fields and store-product-date grain as the original FreshRetailNet schema. No synthetic reconstruction or guessed field mapping is needed. The original Parquet files are preserved in R2 under:

- `external/freshretailnet-lt/v1.0/train.parquet`
- `external/freshretailnet-lt/v1.0/eval.parquet`
- `external/freshretailnet-lt/v1.0/ingestion_manifest.json`

The ingestion audit checks all top-level null counts, null list elements, finite sales values, 24-element hourly arrays, binary hourly stock-status values, duplicate store-product-date keys, and stock-hour count reconciliation. It treats `stock_hour6_22_cnt` as the count of out-of-stock status values in hourly array positions 6 through 21 (16 operating-hour slots), and fails if the count does not reconcile. Daily and hourly normalized sales reconciliation is reported without altering source values. The manifest records missingness for every field; required identifiers, dates, sales targets, stock counts and hourly arrays must be non-null.

The source's sales values are globally normalized quantities, not raw physical units or revenue. The stock flags describe hourly out-of-stock status; they do not provide observed on-hand quantities, supplier receipts or purchase orders.

The separately considered Mendeley dataset, [Retail Transactions and Stocks Data](https://data.mendeley.com/datasets/27x8mjm8k4/1), was not used. Its published description exposes daily sales and on-hand stock, but not the 24-slot hourly sales/status arrays required by this project's validation schema. Mapping it into those fields would invent unavailable information.

## Completed rolling evaluation results

Successful GitHub Actions run: [run 46132777914](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46132777914).

The rolling experiment selected 3,000 store-product series from the 10,000-series official evaluation population using a deterministic SHA-256 ranking. It produced five chronological 14-day test folds and evaluated horizons 1, 7 and 14 days over 70 target dates (2025-05-12 through 2025-07-20). Metrics below compare the calibrated validation-gated specialist with the current LightGBM baseline on the same external cohort.

| Horizon | Baseline MAE | Calibrated MAE | Baseline RMSE | Calibrated RMSE | Baseline WAPE | Calibrated WAPE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 day | 0.5123 | 0.5133 | 0.8103 | 0.8110 | 31.4408% | 31.5034% |
| 7 days | 0.5608 | 0.5613 | 0.8706 | 0.8690 | 34.2189% | 34.2468% |
| 14 days | 0.6010 | 0.6015 | 0.9201 | 0.9179 | 36.4692% | 36.4996% |

Paired 500-replicate store-product cluster-bootstrap results:

| Horizon | Metric | Challenger improvement | 95% interval |
|---:|---|---:|---:|
| 1 day | MAE | -0.199% | [-0.243%, -0.149%] |
| 1 day | RMSE | -0.087% | [-0.138%, -0.033%] |
| 1 day | WAPE | -0.0626 pp | [-0.0764, -0.0469] pp |
| 7 days | MAE | -8.159% | [-17.393%, 1.031%] |
| 7 days | RMSE | +0.185% | [0.053%, 0.322%] |
| 7 days | WAPE | -0.0279 pp | [-0.0595, 0.0036] pp |
| 14 days | MAE | -8.339% | [-19.725%, 4.317%] |
| 14 days | RMSE | +0.240% | [0.097%, 0.385%] |
| 14 days | WAPE | -0.0304 pp | [-0.0713, 0.0158] pp |

Positive error improvement favours the challenger. The challenger is worse on all reported point estimates except RMSE at 7 and 14 days; those RMSE gains are small. The 7- and 14-day MAE and WAPE intervals cross zero. The 1-day MAE, RMSE and WAPE intervals exclude zero in the unfavourable direction. **Do not promote the challenger from these results.** Bootstrap intervals quantify cross-sectional store-product uncertainty conditional on the selected temporal windows; they do not quantify uncertainty across future time periods.

## Inventory simulation

The 70-day H1 prediction window covered 2025-05-12 through 2025-07-20. Of 3,000 selected series, 2,613 (87.1%) had a complete continuous 70-day prediction history and were included; 387 incomplete series were excluded.

Under the explicitly illustrative assumptions (initial stock 0, holding cost 0.05 per unit-day, shortage penalty 2.0 per unit, ordering cost 5.0 per order), simulated fill rates were:

- 7-day lead / 1-day review / unconstrained: 84.47% baseline versus 84.13% calibrated.
- 7-day lead / 7-day review / 14-day capacity / 7-day order cap / pack size 6: 66.98% baseline versus 66.70% calibrated.

These are policy simulations on normalized observed-sales proxies, not measured retailer savings or actual service levels. The source does not identify latent demand, actual starting inventory, procurement cost, supplier lead-time distributions, expiry or spoilage.

## Interpretation and promotion gate

FreshRetailNet-LT is a separate external cohort. This is an external rolling evaluation with models trained and selected within that dataset's chronological folds; it is **not** a frozen-model test on the original FreshRetailNet-50K store-product population. Its official labeled evaluation split is only seven days (2025-07-14 to 2025-07-20), so it also does not independently establish a full 14-day post-arrival holdout for a seven-day replenishment policy. Keep these results separate from original FreshRetailNet-50K metrics and do not claim same-population later-holdout validation.

## Current external experiment

Workflow: [FreshRetailNet-LT External Temporal and Inventory Validation](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/workflows/freshretailnet-lt-validation.yml)

The workflow:
1. Downloads the pinned release, verifies SHA-256 and schema, then stages both splits in R2.
2. Runs the same leakage-aware rolling segment-specialist engine on the combined external time history with five chronological folds and 14 test days per fold (70 target dates in total).
3. Runs 500 paired store-product cluster-bootstrap replicates on the saved predictions.
4. Uses continuous H1 predictions over the 70-day block for inventory simulations with 1-, 3- and 7-day lead times, plus a constrained 7-day lead / 7-day review scenario.

The 70-day H1 inventory gate requires a contiguous global date range and at least 1,000 store-product series with a complete daily prediction record for the entire block. Incomplete series are excluded and reported. This avoids the original seven-day lead-time test-horizon boundary.

## Status and interpretation

The first end-to-end external validation run completed successfully: [GitHub Actions run 46132777914](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46132777914). It verified the source checksums and R2 uploads, completed the five-fold rolling forecasts, published paired cluster-bootstrap comparisons, and completed the 70-day inventory scenarios.

A stricter ingestion audit was added to `scripts/prepare_freshretailnet_lt_r2.py`. It now records top-level missing values for every field and nested-list nulls, checks 24 hourly values, binary status codes, finite sales, duplicate keys, and exact reconciliation of `stock_hour6_22_cnt` against hourly status positions 6..21. Its end-to-end rerun is [GitHub Actions run 46591133369](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46591133369). The download/checksum/R2-ingestion step and all evaluation-script compilation checks have passed; the rolling evaluation is still running. The final full-field missingness counts will be available in the R2 ingestion manifest after that run completes.

The official July 14–20, 2025 labeled evaluation is part of this external dataset's later period. The rolling evaluation is an expanding-window historical simulation on a new dataset population, not an independent test of the same 50,000 series from the original benchmark. Keep the original and external results separate.

All inventory costs, initial stock, capacity, MOQ and pack-size inputs remain illustrative assumptions. Observed sales can be stockout-censored; the simulation does not establish latent demand or measured operating savings.
