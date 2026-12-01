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

The pinned public source has the same 19-field schema and store-product-date grain used by the project. The original Parquet files are preserved in R2 under:

- `external/freshretailnet-lt/v1.0/train.parquet`
- `external/freshretailnet-lt/v1.0/eval.parquet`
- `external/freshretailnet-lt/v1.0/ingestion_manifest.json`

The final audit completed successfully in [run 46591133369](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46591133369). Training contains 7,869,549 rows, 22,939 series and 770 unique dates from 2023-06-05 to 2025-07-13. Evaluation contains 70,000 rows, 10,000 series and seven dates from 2025-07-14 to 2025-07-20. Both files contain the same 19 columns and matching data types.

**Missing values:** all 19 fields have zero top-level nulls in both splits. Both nested hourly arrays (`hours_sale` and `hours_stock_status`) have zero null elements in both splits.

**Stock semantics:** each row has 24 hourly sales values and 24 hourly binary stock-status values (0/1). `stock_hour6_22_cnt` is the count of status=1 in array positions 6–21, the 16 operating-hour slots from 06:00 to 22:00. The audit checked all 7,869,549 training rows and 70,000 evaluation rows: **zero count mismatches**. The count ranges from 0 to 16.

**Sales reconciliation:** daily `sale_amount` reconciles to the sum of the 24 `hours_sale` values in every row (zero rows beyond the 1e-5 tolerance). Maximum absolute difference was 2.84e-14 for training and 3.55e-15 for evaluation. Values were preserved without adjustment.

The source's sales values are normalized quantities, not raw physical units or revenue. The stock flags describe hourly out-of-stock status; they do not provide observed on-hand quantities, supplier receipts or purchase orders.

The separately considered Mendeley dataset, [Retail Transactions and Stocks Data](https://data.mendeley.com/datasets/27x8mjm8k4/1), was not used. Its published description exposes daily sales and on-hand stock, but not the 24-slot hourly sales/status arrays required by this project's validation schema. Mapping it into those fields would invent unavailable information.

## Completed rolling evaluation results

The expanded-audit run completed successfully: [GitHub Actions run 46591133369](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46591133369).

The rolling experiment selected 3,000 store-product series from the 10,000-series official evaluation population using deterministic SHA-256 ranking. It produced five chronological 14-day test folds and evaluated horizons 1, 7 and 14 days over 70 target dates (2025-05-12 through 2025-07-20). Metrics below compare the calibrated validation-gated specialist with the current LightGBM baseline on the same external cohort.

| Horizon | Baseline MAE | Calibrated MAE | Baseline RMSE | Calibrated RMSE | Baseline WAPE | Calibrated WAPE |
|---:|---:|---:|---:|---:|---:|---:|
| 1 day | 0.51220 | 0.51322 | 0.81029 | 0.81080 | 31.4375% | 31.5004% |
| 7 days | 0.56184 | 0.56256 | 0.87218 | 0.87056 | 34.2796% | 34.3237% |
| 14 days | 0.60284 | 0.60335 | 0.92235 | 0.92016 | 36.5808% | 36.6117% |

Paired 500-replicate store-product cluster-bootstrap results:

| Horizon | Metric | Challenger improvement | 95% interval |
|---:|---|---:|---:|
| 1 day | MAE | -0.200% | [-0.244%, -0.151%] |
| 1 day | RMSE | -0.063% | [-0.116%, -0.006%] |
| 1 day | WAPE | -0.0629 pp | [-0.0773, -0.0469] pp |
| 1 day | Bias change | -0.235 pp | [-0.280, -0.193] pp |
| 7 days | MAE | -0.129% | [-0.242%, -0.034%] |
| 7 days | RMSE | +0.185% | [+0.054%, +0.321%] |
| 7 days | WAPE | -0.0441 pp | [-0.0822, -0.0117] pp |
| 7 days | Bias change | -0.189 pp | [-0.264, -0.109] pp |
| 14 days | MAE | -0.084% | [-0.191%, +0.032%] |
| 14 days | RMSE | +0.237% | [+0.098%, +0.369%] |
| 14 days | WAPE | -0.0308 pp | [-0.0690, +0.0118] pp |
| 14 days | Bias change | -0.105 pp | [-0.180, -0.031] pp |

Positive error improvement favours the challenger. The calibrated challenger is worse on MAE and WAPE at all three horizons. RMSE improves slightly at 7 and 14 days, with bootstrap intervals above zero, but the absolute gains are small. The 1-day and 7-day MAE/WAPE intervals exclude zero in the unfavourable direction; 14-day MAE and WAPE intervals cross zero. Do not promote the challenger based on this evidence. Bootstrap intervals quantify cross-sectional store-product uncertainty conditional on the selected temporal windows; they do not quantify uncertainty across future time periods.

## Inventory simulation

The 70-day H1 prediction window covered 2025-05-12 through 2025-07-20. Of 3,000 selected series, 2,613 (87.1%) had a complete continuous 70-day prediction history and were included; 387 incomplete series were excluded.

Under illustrative assumptions (initial stock 0, holding cost 0.05 per unit-day, shortage penalty 2.0 per unit, ordering cost 5.0 per order):

- Seven-day lead / daily review / unconstrained: **84.48%** baseline versus **84.11%** calibrated fill rate.
- Seven-day lead / seven-day review / 14-day capacity / seven-day order cap / pack size 6: **66.80%** baseline versus **66.63%** calibrated fill rate.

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

A stricter ingestion audit was added to `scripts/prepare_freshretailnet_lt_r2.py`. It records top-level missing values for every field and nested-list nulls, checks 24 hourly values, binary status codes, finite sales, duplicate keys, and reconciliation of `stock_hour6_22_cnt` against hourly stock-status positions 6..21. The completed end-to-end rerun is [GitHub Actions run 46591133369](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/46591133369). The audit and rolling evaluation completed successfully: all 19 fields have zero top-level nulls, both hourly arrays have zero null elements, there are zero stock-count mismatches and zero daily/hourly sales reconciliation failures. The final metrics and limitations are reported above. The new [executive decision report](EXECUTIVE_DECISION_REPORT.md) summarizes the no-promotion decision.

The official July 14–20, 2025 labeled evaluation is part of this external dataset's later period. The rolling evaluation is an expanding-window historical simulation on a new dataset population, not an independent test of the same 50,000 series from the original benchmark. Keep the original and external results separate.

All inventory costs, initial stock, capacity, MOQ and pack-size inputs remain illustrative assumptions. Observed sales can be stockout-censored; the simulation does not establish latent demand or measured operating savings.
