# Point-forecast benchmark

## Current feature-contract v1 result

**Workflow:** [Train FreshRetailNet Demand Model #48270259824](https://github.com/Harshithpatali/freshretailnet-demand-intelligence/actions/runs/48270259824)  
**Commit:** `fe5ffb5f81da1dd67794baf9dbc806e8b8acd5b6`  
**Feature contract:** `2026-12-09-v1`  
**Status:** successful training and artifact publication; forecast-time feature audit passed.

## Evaluation setup

| Field | Value |
|---|---|
| Dataset | FreshRetailNet-50K |
| Target | Observed daily `sale_amount`; globally normalized, not raw units, revenue or latent demand |
| Forecast horizon | One day ahead |
| Training rows | 3,450,000 |
| Validation rows | 700,000 |
| Evaluation rows | 350,000 |
| Validation dates | 2024-06-12 to 2024-06-25 |
| Evaluation dates | 2024-06-26 to 2024-07-02 |
| Model | LightGBM |
| Benchmark | Seasonal naive, lag 7 |
| Model best iteration | 113 |
| Approved model features | 23 |
| Feature availability audit | Passed; no unreviewed source columns or selected unverified fields |

## Validation and held-out evaluation results

The 14-day validation result and the seven-day held-out evaluation must be kept separate.

| Metric | Validation LightGBM | Validation naive | Held-out LightGBM | Held-out naive |
|---|---:|---:|---:|---:|
| MAE | 0.36746 | 0.47466 | **0.42037** | 0.49907 |
| RMSE | 0.60991 | 0.79260 | **0.72131** | 0.83582 |
| WAPE | 32.60% | 42.12% | **35.23%** | 41.83% |
| Bias | +0.46% | -6.67% | +2.11% | +0.28% |

On the held-out evaluation, LightGBM achieves **15.8% lower MAE**, **13.7% lower RMSE** and **15.8% lower WAPE** than seasonal naive. The 22.6% MAE reduction is the validation result, not the held-out result. Held-out aggregate bias is +2.11%.

The model improves on the seasonal-naive reference across the reported held-out error metrics. These gains are meaningful, but smaller than the validation gains and based on a seven-date evaluation.

## Approved feature set

The model uses an explicit allowlist rather than dynamically admitting every source column that is not excluded:

- Static entity identifiers: city, store, management group, product category and product IDs.
- Deterministic target-date features: weekday, day of month, month, ordinal day and week of year.
- Prior-only history: sales lags 1/7/14/28, stock-status lags 1/7/14/28, and 7-/28-day sales rolling mean plus 7-day rolling standard deviation.

The feature contract excludes target-day discount, holiday/activity indicators and realized weather fields because the public dataset does not supply timestamped evidence that they were available before the forecast issue time. Same-day sales and stock observations are also excluded. New source columns cause the training workflow to fail until they are reviewed.

## Validation interpretation and limitations

- The final evaluation covers seven dates. The 350,000 rows are repeated store-product observations, not 350,000 independent temporal observations.
- The target is observed, globally normalized sales. Stockouts can censor it; it is not identified unconstrained demand.
- The evaluation dates were used in previous project experiments. The feature-contract rerun does not create a new untouched holdout.
- A separate later snapshot is still required for a fresh frozen-model promotion decision.
- These results are an offline benchmark and do not establish inventory savings or realized retail service levels.

## Historical pre-contract benchmark

The earlier feature specification reported MAE 0.38682, RMSE 0.67889, WAPE 32.42% and bias -5.40%. Those figures are retained as historical experiment evidence only. The current headline benchmark is the feature-contract v1 rerun above.
