"""Regression tests for the leakage-aware daily feature builder."""
from datetime import date, timedelta

import polars as pl

from src.train_model import load_features_from_frame


def _daily_frame() -> pl.DataFrame:
    rows = []
    start = date(2024, 1, 1)
    for store_id, offset in (("store-a", 0.0), ("store-b", 100.0)):
        for day in range(9):
            rows.append(
                {
                    "store_id": store_id,
                    "product_id": "product-1",
                    "dt": (start + timedelta(days=day)).isoformat(),
                    "sale_amount": offset + day + 1.0,
                    "hours_sale": [offset + day + 1.0] * 24,
                    "hours_stock_status": [1] * 24,
                    "stock_hour6_22_cnt": 0,
                }
            )
    return pl.DataFrame(rows)


def test_lags_and_rolling_features_use_only_prior_rows_within_each_series():
    result = load_features_from_frame(_daily_frame())
    target_day = result.filter(pl.col("date") == date(2024, 1, 8))

    store_a = target_day.filter(pl.col("store_id") == "store-a").row(0, named=True)
    store_b = target_day.filter(pl.col("store_id") == "store-b").row(0, named=True)

    assert store_a["sales_lag_1"] == 7.0
    assert store_a["sales_lag_7"] == 1.0
    assert store_a["sales_roll_mean_7"] == 4.0
    assert store_b["sales_lag_1"] == 107.0
    assert store_b["sales_lag_7"] == 101.0
    assert store_b["sales_roll_mean_7"] == 104.0


def test_current_day_target_derived_columns_are_not_model_features():
    result = load_features_from_frame(_daily_frame())
    feature_columns = set(result.columns) - {"date", "sale_amount"}

    forbidden = {
        "hours_sale",
        "hours_stock_status",
        "hourly_sales_sum",
        "hourly_sales_mean",
        "hourly_sales_peak",
        "hourly_slots",
        "stock_status_sum",
        "stock_status_slots",
        "stock_hour6_22_cnt",
    }
    assert feature_columns.isdisjoint(forbidden)
    assert {"sales_lag_1", "sales_lag_7", "sales_roll_mean_7"} <= feature_columns
