# Stockout-censored demand: what the model can and cannot estimate

## The central distinction

The forecasting target in this project is **observed sales** (sale_amount). It is not automatically equal to customer demand.

When a product is available, recorded sales can reflect the purchases that occurred. When a product is out of stock, some customers may leave, substitute another product or return later. Those purchases are not present in the observed sales record. Consequently, observed sales during an out-of-stock period can be lower than the demand that would have occurred if the product had remained available.

A useful conceptual distinction is:

- **Observed sales:** recorded transactions for the product.
- **Unconstrained or latent demand:** the counterfactual quantity customers would have purchased if the product had been available.
- **Stockout exposure:** an availability indicator or duration that helps describe when observed sales may be censored.

The counterfactual latent demand is not directly observed in this dataset.

## What the dataset provides

FreshRetailNet-LT includes 24 hourly sales values and 24 hourly binary stock-status values per store-product-day. The project audit verifies that:

- Each hourly array has 24 elements.
- Stock-status values are binary.
- stock_hour6_22_cnt matches the count of status value 1 in positions 6 through 21.
- Daily sale_amount reconciles with the sum of hourly sales values within the audit tolerance.

The stock flags describe hourly out-of-stock status. They do **not** provide exact on-hand inventory quantities, replenishment receipts, purchase orders, customer arrivals, substitution behaviour or lost-sales labels.

## Why simply adding estimated lost sales is unsafe

A tempting calculation is to estimate an hourly sales rate from in-stock hours and multiply it by the number of out-of-stock hours. This can be useful as a sensitivity scenario, but it is not automatically a valid estimate of lost sales.

The method assumes that the rate observed during available hours is representative of the rate that would have occurred during unavailable hours. That assumption can fail because:

- Demand varies by hour, weekday, promotion and local events.
- Stockouts may occur precisely when demand is unusually high.
- Customers may substitute another product or defer a purchase.
- Replenishment and stock allocation may respond to expected demand.
- The availability process is not random.

Therefore, the project must not describe a rate-imputed quantity as measured lost sales or ground-truth latent demand.

## The project's diagnostic approach

The current sensitivity workflow uses a deliberately limited validation design:

1. Reconcile hourly stock-status coding with the independent stock_hour6_22_cnt field across the source rows.
2. Estimate hourly sales rates using **training-only in-stock observations**, grouped by store, product and hour. Use the global training in-stock hourly mean only when a group has no in-stock observations.
3. Run an out-of-time pseudo-censoring test on evaluation hours known to be in stock: hide their observed hourly sales and predict them using the training-only rate estimates.
4. Report MAE, RMSE, WAPE, bias and the global-fallback rate for that pseudo-censoring test.
5. For genuinely out-of-stock hours, report 0.5x, 1.0x and 1.5x sensitivity scenarios around the rate-imputation proxy.

The pseudo-censoring test evaluates whether the rate estimator can predict observed sales for hours when the product was available. It does **not** validate the unobservable counterfactual during actual stockouts. No imputed value is promoted to a supervised demand label.

## How to explain this in an interview

> “The model predicts observed sales, not true unconstrained demand. During stockouts, sales can be censored because customers cannot buy the unavailable product. We have hourly stock-status flags, so we can quantify exposure and run diagnostics. We also test a training-only in-stock hourly-rate estimator on held-out in-stock hours using pseudo-censoring. That tests prediction of observed sales when the product is available; it does not prove what customers would have bought during an actual stockout. I therefore keep imputed demand as a sensitivity analysis rather than treating it as ground truth.”

## What would be needed for stronger identification

A stronger latent-demand study would require additional operational evidence, ideally:

- Timestamped on-hand inventory and stock movement records.
- Replenishment orders, receipts and delivery timestamps.
- Product substitutions and basket-level transactions.
- Store opening hours and product listing/assortment changes.
- Promotion and price histories with publication timestamps.
- A defensible identification strategy, such as a validated structural model, natural experiment or randomized availability intervention.

Without such information and a validated identification design, the project should report observed-sales forecasting and stockout-exposure sensitivity—not claim causal lost-sales recovery.

## Related reports

- [Final validation and promotion protocol](FINAL_VALIDATION_AND_PROMOTION.md)
- [External temporal validation](FRESHRETAILNET_LT_VALIDATION.md)
- [Demand censoring sensitivity results](results/demand_censoring_sensitivity.md)
