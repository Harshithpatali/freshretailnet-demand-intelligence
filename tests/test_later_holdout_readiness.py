"""Tests for the fail-closed later untouched holdout gate."""
import sys
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.later_holdout_readiness import validate_later_holdout


def make_holdout(days=14, status=None, stock_count=0):
    start = date(2024, 7, 3)
    statuses = status if status is not None else [0] * 24
    return pl.DataFrame({
        "store_id": ["s1"] * days,
        "product_id": ["p1"] * days,
        "dt": [(start + timedelta(days=i)).isoformat() for i in range(days)],
        "sale_amount": [1.0] * days,
        "hours_sale": [[0.0] * 24 for _ in range(days)],
        "hours_stock_status": [statuses] * days,
        "stock_hour6_22_cnt": [stock_count] * days,
    })


def test_accepts_contiguous_later_snapshot_with_valid_hourly_encoding():
    result = validate_later_holdout("2024-07-02", 1, make_holdout())
    assert result["status"] == "READY_FOR_FROZEN_MODEL_EVALUATION"
    assert result["later_holdout_days"] == 14
    assert result["model_scoring_performed"] is False


def test_rejects_stock_status_that_does_not_reconcile_to_source_count():
    statuses = [0] * 6 + [1] + [0] * 17
    with pytest.raises(ValueError, match="fail reconciliation"):
        validate_later_holdout("2024-07-02", 1, make_holdout(status=statuses, stock_count=0))


def test_rejects_hourly_arrays_that_are_not_24_slots():
    frame = make_holdout()
    frame = frame.with_columns(pl.lit([0.0] * 23).alias("hours_sale"))
    with pytest.raises(ValueError, match="24-hour"):
        validate_later_holdout("2024-07-02", 1, frame)


def test_rejects_non_binary_stock_status():
    statuses = [0] * 23 + [2]
    with pytest.raises(ValueError, match="non-binary"):
        validate_later_holdout("2024-07-02", 1, make_holdout(status=statuses))
