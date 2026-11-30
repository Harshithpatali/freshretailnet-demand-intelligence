"""Unit tests for the hierarchical availability-aware rate estimator."""
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.demand_censoring_sensitivity import build_hierarchical_hourly_rates, score_hourly_with_rates


def frame(rows):
    return pl.DataFrame(rows, schema={
        "store_id": pl.String, "product_id": pl.String, "day_of_week": pl.Int8,
        "hour_of_day": pl.Int8, "stock_status": pl.Int8, "hourly_sales": pl.Float64,
    })


def test_rates_are_fitted_only_on_available_training_hours():
    train = frame([
        {"store_id":"s1","product_id":"p1","day_of_week":1,"hour_of_day":9,"stock_status":0,"hourly_sales":10.0},
        {"store_id":"s1","product_id":"p1","day_of_week":1,"hour_of_day":9,"stock_status":0,"hourly_sales":20.0},
        {"store_id":"s1","product_id":"p1","day_of_week":1,"hour_of_day":9,"stock_status":1,"hourly_sales":999.0},
        {"store_id":"s1","product_id":"p2","day_of_week":1,"hour_of_day":9,"stock_status":0,"hourly_sales":4.0},
    ])
    series, store, _, _, _ = build_hierarchical_hourly_rates(train)
    p1 = series.filter(pl.col("product_id") == "p1").row(0, named=True)
    assert p1["series_hour_rate"] == 15.0
    assert p1["series_rate_n"] == 2
    assert store["store_hour_rate"].item() == 34.0 / 3.0


def test_stockout_imputation_uses_frozen_rates_not_target_hour_sales():
    train = frame([
        {"store_id":"s1","product_id":"p1","day_of_week":1,"hour_of_day":9,"stock_status":0,"hourly_sales":10.0},
        {"store_id":"s1","product_id":"p1","day_of_week":1,"hour_of_day":9,"stock_status":0,"hourly_sales":20.0},
    ])
    evaluation = frame([
        {"store_id":"s1","product_id":"p1","day_of_week":1,"hour_of_day":9,"stock_status":1,"hourly_sales":0.0},
        {"store_id":"s1","product_id":"p1","day_of_week":1,"hour_of_day":9,"stock_status":0,"hourly_sales":999.0},
    ])
    scored = score_hourly_with_rates(evaluation, build_hierarchical_hourly_rates(train))
    assert scored["expected_lost_sales_hour"][0] > 0
    assert scored["expected_lost_sales_hour"][1] == 0.0
    assert scored["hour_rate"][0] == scored["hour_rate"][1]


def test_unseen_store_product_uses_global_weekday_hour_fallback():
    train = frame([
        {"store_id":"s1","product_id":"p1","day_of_week":1,"hour_of_day":9,"stock_status":0,"hourly_sales":12.0},
        {"store_id":"s2","product_id":"p2","day_of_week":1,"hour_of_day":9,"stock_status":0,"hourly_sales":8.0},
    ])
    evaluation = frame([
        {"store_id":"new","product_id":"newp","day_of_week":1,"hour_of_day":9,"stock_status":1,"hourly_sales":0.0},
    ])
    scored = score_hourly_with_rates(evaluation, build_hierarchical_hourly_rates(train))
    assert scored["global_fallback"].to_list() == [True]
    assert scored["expected_lost_sales_hour"].to_list() == [10.0]
