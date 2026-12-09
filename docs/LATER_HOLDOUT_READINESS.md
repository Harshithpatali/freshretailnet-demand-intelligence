# Later untouched evaluation: data requirement and promotion gate

The currently published benchmark data has an evaluation end date of **2024-07-02**. The existing model and segment experiments have already used dates through that boundary. Reusing those dates or carving another split from the same used evaluation period would not be an independent later holdout.

## Public source audit — 9 December 2026

The official [Dingdong-Inc/FreshRetailNet-50K v1.0 dataset card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) documents two splits: `train` (4.5 million rows) and `eval` (350,000 rows), with 4.85 million observations in total. The [Hugging Face data viewer](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/viewer) shows the training dates beginning on 28 March 2024 and ending on 25 June 2024; this repository's audited evaluation partition ends on 2 July 2024. The public dataset's `data/` directory contains only `train.parquet` and `eval.parquet` in the released snapshot.

This is a fixed benchmark release, not a continuing daily feed. The official v1.0 files therefore do not provide the required post-2-July-2024 observations. A copy or mirror of the same v1.0 files is not a later holdout and cannot pass the provenance gate. I have not substituted FreshRetailNet-LT or generated synthetic dates.

**Current conclusion:** the later untouched holdout cannot be completed from the publicly released FreshRetailNet-50K v1.0 files alone. It requires a separately sourced later extract from the original population, with documented origin, extraction time and permission to use it.

## Required input

Upload a separately sourced and previously unused daily Parquet snapshot to the configured R2 bucket at:

`raw/later_holdout.parquet`

It must contain the same store-product-day grain and at least these fields:

- `store_id`
- `product_id`
- `dt`
- `sale_amount`
- `hours_sale`
- `hours_stock_status`

The readiness gate also requires:

- every target date strictly after 2024-07-02;
- at least 14 contiguous daily dates (to include seven-day replenishment arrivals and a post-arrival observation period);
- no duplicate store-product-date rows;
- at least 95% of the benchmark store-product population;
- exactly 24 sales/status slots per row, binary stock-status values, and an exact reconciliation between status code `1` in hours 6–21 and `stock_hour6_22_cnt`.

The snapshot should be obtained independently, have a documented extraction timestamp and source/version, and must not be used for model or calibration tuning. Do not fill missing future observations with synthetic records.

## Run the gate

After uploading the new object, run **Later Untouched Holdout Readiness Gate** from GitHub Actions. The workflow downloads the existing `raw/eval.parquet` and the separate later snapshot, validates strict date separation, duration, continuity, duplicates and population coverage, then publishes a provenance manifest and readiness report to:

`validation-gates/later-holdout/later_holdout_readiness.json`

A successful readiness check does **not** score any model. The next stage must freeze the current production and challenger artifacts, score the later file once, evaluate H7/H14 forecasts and rerun inventory policies with at least seven-day lead times. Do not tune using this final holdout. If the R2 object is absent, the workflow intentionally fails closed rather than creating a misleading test window.

## Current status

No later score is published by this repository yet. The later-snapshot object is a required external data dependency; the project source does not contain a later date range beyond the existing benchmark.
