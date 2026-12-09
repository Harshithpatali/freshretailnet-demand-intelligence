"""Explicit feature contract for forecast-time-safe FreshRetailNet models.

The source dataset contains realized weather and commercial fields but does not
provide issue-time vintages for them. They are excluded until their availability
before the forecast cutoff can be demonstrated.
"""
from __future__ import annotations

FEATURE_CONTRACT_VERSION = "2026-12-09-v1"

# Public source schema from Dingdong-Inc/FreshRetailNet-50K.
KNOWN_DATASET_FIELDS = frozenset({
    "city_id", "store_id", "management_group_id", "first_category_id",
    "second_category_id", "third_category_id", "product_id", "dt",
    "sale_amount", "hours_sale", "stock_hour6_22_cnt", "hours_stock_status",
    "discount", "holiday_flag", "activity_flag", "precpt",
    "avg_temperature", "avg_humidity", "avg_wind_level",
})

STATIC_ENTITY_FEATURES = (
    "city_id", "store_id", "management_group_id", "first_category_id",
    "second_category_id", "third_category_id", "product_id",
)

DETERMINISTIC_TARGET_DATE_FEATURES = (
    "day_of_week", "day_of_month", "month", "day_of_year", "week_of_year",
    "target_day_of_week", "target_day_of_month", "target_month",
    "target_dow_sin", "target_dow_cos",
)

PAST_ONLY_FEATURES = (
    "sales_lag_1", "sales_lag_7", "sales_lag_14", "sales_lag_28",
    "stock_status_lag_1", "stock_status_lag_7",
    "stock_status_lag_14", "stock_status_lag_28",
    "sales_roll_mean_7", "sales_roll_mean_28", "sales_roll_std_7",
)

PAST_ONLY_STOCKOUT_FEATURES = (
    "stockout_hours_lag_1", "stockout_hours_roll_max_7",
)

# These fields are observed for the target date in the public snapshot.
# Without timestamped publication/forecast vintages they cannot be assumed
# available when a real forecast is issued.
UNVERIFIED_TARGET_DAY_FEATURES = (
    "discount", "holiday_flag", "activity_flag", "precpt",
    "avg_temperature", "avg_humidity", "avg_wind_level",
)

DATASET_TARGET_DATE_FLAGS = ("holiday_flag", "activity_flag")

_POINT_FEATURES = (
    STATIC_ENTITY_FEATURES
    + DETERMINISTIC_TARGET_DATE_FEATURES[:5]
    + PAST_ONLY_FEATURES
)
_QUANTILE_FEATURES = _POINT_FEATURES + PAST_ONLY_STOCKOUT_FEATURES

_REQUIRED_FEATURES = frozenset({
    "store_id", "product_id", "day_of_week", "sales_lag_1", "sales_lag_7",
})


def validate_known_dataset_schema(dataset_columns) -> None:
    """Fail closed when the source adds a field that has not been reviewed."""
    unknown = sorted(set(dataset_columns) - KNOWN_DATASET_FIELDS)
    if unknown:
        raise ValueError(
            "Unreviewed FreshRetailNet source columns detected: "
            f"{unknown}. Classify their forecast-time availability before training."
        )


def forecast_feature_columns(available_columns, *, include_stockout_context=False):
    """Return the explicit point or quantile model feature list in stable order."""
    available = set(available_columns)
    required_missing = sorted(_REQUIRED_FEATURES - available)
    if required_missing:
        raise ValueError(
            "Required forecast-safe features are missing: "
            f"{required_missing}"
        )
    contract = _QUANTILE_FEATURES if include_stockout_context else _POINT_FEATURES
    return [name for name in contract if name in available]


def target_calendar_feature_audit(dataset_columns, selected_features=None) -> dict:
    """Document included and excluded source fields for a forecast-time contract."""
    source_columns = set(dataset_columns)
    selected = list(selected_features or [])
    unverified_present = sorted(
        set(UNVERIFIED_TARGET_DAY_FEATURES).intersection(source_columns)
    )
    selected_unverified = sorted(
        set(UNVERIFIED_TARGET_DAY_FEATURES).intersection(selected)
    )
    unknown = sorted(source_columns - KNOWN_DATASET_FIELDS)
    return {
        "contract_version": FEATURE_CONTRACT_VERSION,
        "deterministic_target_date_features_used": list(
            DETERMINISTIC_TARGET_DATE_FEATURES[:5]
        ),
        "dataset_target_date_flags_excluded": sorted(
            set(DATASET_TARGET_DATE_FLAGS).intersection(source_columns)
        ),
        "unverified_target_day_fields_excluded": unverified_present,
        "selected_model_features": selected,
        "selected_unverified_fields": selected_unverified,
        "unreviewed_source_fields": unknown,
        "feature_contract_passed": not unknown and not selected_unverified,
        "excluded_reason": (
            "Discount and target-day weather/calendar measurements have no "
            "documented publication time or timestamped issue-time contract in the source dataset. "
            "They are excluded until availability before the forecast issue time "
            "is evidenced. Current-day sales and stock observations are also "
            "excluded; only historical lagged values are admitted."
        ),
        "forecast_time_availability": {
            "entity_ids": "static identifiers, available at forecast time",
            "deterministic_date_fields": "known once the target date is selected",
            "historical_sales_and_stock": "shifted/rolling values from prior dates only",
            "discount": "not certified at forecast issue time; excluded",
            "weather": "realized observations without forecast vintages; excluded",
            "holiday_flag": "not certified at forecast issue time; excluded",
            "activity_flag": "not certified at forecast issue time; excluded",
        },
        "promotion_gate": (
            "Admit a target-day discount, holiday, activity or weather field only "
            "when a timestamped upstream source proves it was available before "
            "the forecast cutoff."
        ),
    }
