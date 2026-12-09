"""Regression tests for the leakage-aware daily feature builder."""
from datetime import date, timedelta

import polars as pl
import pytest

from src.train_model import load_features_from_frame
from scripts.feature_availability_audit import (
    forecast_feature_columns,
    target_calendar_feature_audit,
    validate_known_dataset_schema,
)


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



def test_point_model_uses_explicit_forecast_time_allowlist():
    frame = _daily_frame().with_columns(
        pl.lit(0.9).alias("discount"),
        pl.lit(2.0).alias("precpt"),
        pl.lit(18.0).alias("avg_temperature"),
        pl.lit(70.0).alias("avg_humidity"),
        pl.lit(1.5).alias("avg_wind_level"),
        pl.lit(1).alias("holiday_flag"),
        pl.lit(1).alias("activity_flag"),
    )
    result = load_features_from_frame(frame)
    feature_columns = set(result.columns) - {"date", "sale_amount"}
    assert {"store_id", "product_id", "sales_lag_1", "sales_lag_7"} <= feature_columns
    assert not {
        "discount", "precpt", "avg_temperature", "avg_humidity",
        "avg_wind_level", "holiday_flag", "activity_flag",
    }.intersection(feature_columns)
    assert feature_columns == set(forecast_feature_columns(result.columns))


def test_feature_contract_audit_reports_unverified_target_day_fields():
    source_columns = {
        "city_id", "store_id", "product_id", "dt", "sale_amount",
        "hours_sale", "hours_stock_status", "stock_hour6_22_cnt",
        "discount", "precpt", "avg_temperature", "avg_humidity",
        "avg_wind_level", "holiday_flag", "activity_flag",
        "management_group_id", "first_category_id", "second_category_id",
        "third_category_id",
    }
    selected = ["store_id", "product_id", "sales_lag_1", "day_of_week"]
    audit = target_calendar_feature_audit(source_columns, selected)
    assert audit["feature_contract_passed"] is True
    assert audit["selected_unverified_fields"] == []
    assert set(audit["unverified_target_day_fields_excluded"]) == {
        "discount", "precpt", "avg_temperature", "avg_humidity",
        "avg_wind_level", "holiday_flag", "activity_flag",
    }


def test_feature_contract_fails_closed_on_unreviewed_source_column():
    with pytest.raises(ValueError, match="Unreviewed FreshRetailNet source columns"):
        validate_known_dataset_schema({"store_id", "product_id", "new_future_signal"})


def test_feature_selector_rejects_missing_required_history():
    with pytest.raises(ValueError, match="Required forecast-safe features are missing"):
        forecast_feature_columns({"store_id", "product_id", "day_of_week"})



def test_quantile_model_uses_same_allowlist_and_only_prior_stockout_context():
    from src.train_quantile_models import make_features

    frame = _daily_frame().with_columns(
        pl.lit(0).alias("stock_hour6_22_cnt"),
        pl.lit(0.9).alias("discount"),
        pl.lit(2.0).alias("precpt"),
        pl.lit(18.0).alias("avg_temperature"),
        pl.lit(70.0).alias("avg_humidity"),
        pl.lit(1.5).alias("avg_wind_level"),
        pl.lit(1).alias("holiday_flag"),
        pl.lit(1).alias("activity_flag"),
    )
    result = make_features(frame)
    model_features = set(forecast_feature_columns(
        result.columns, include_stockout_context=True
    ))
    assert {"stockout_hours_lag_1", "stockout_hours_roll_max_7"} <= model_features
    assert not {
        "discount", "precpt", "avg_temperature", "avg_humidity",
        "avg_wind_level", "holiday_flag", "activity_flag",
        "stock_hour6_22_cnt", "hours_sale", "hours_stock_status",
    }.intersection(model_features)



def test_optional_discount_covariate_is_joined_from_prior_observation_only():
    from experiments.demand_intelligence.segment_multihorizon import (
        add_lagged_optional_covariates,
    )

    raw = _daily_frame().with_columns(
        pl.Series("discount", [0.80 + 0.01 * i for i in range(9)]
                  + [0.90 + 0.01 * i for i in range(9)])
    )
    base = load_features_from_frame(raw)
    enriched = add_lagged_optional_covariates(base, raw, ["discount"])
    row = enriched.filter(
        (pl.col("store_id") == "store-a")
        & (pl.col("date") == date(2024, 1, 8))
    ).row(0, named=True)
    assert row["discount_lag1"] == pytest.approx(0.86)
    assert "discount" not in enriched.columns
