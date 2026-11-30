"""Synthetic future-period stress test; never a substitute for real holdout data.

Creates a deterministic demand process with known hourly latent demand, injects
stockouts, and checks (1) the later-holdout data contract and (2) the censoring
rate estimator against known synthetic ground truth. Outputs are labelled
SYNTHETIC and must not be reported as real-world generalization evidence.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import polars as pl

from scripts.later_holdout_readiness import validate_later_holdout
from scripts.demand_censoring_sensitivity import (
    build_hierarchical_hourly_rates,
    score_hourly_with_rates,
)


def make_synthetic(seed: int = 20261130, series_count: int = 120):
    rng = np.random.default_rng(seed)
    start = date(2024, 7, 3)
    train_rows, holdout_rows, truth_rows = [], [], []
    series_params = []
    for s in range(series_count):
        store, product = f"store_{s % 12:02d}", f"product_{s:04d}"
        base = float(rng.uniform(0.15, 1.8))
        weekend = float(rng.uniform(0.75, 1.3))
        hour_shape = np.array([0.35 + 0.65 * np.exp(-((h - 14) / 5) ** 2) for h in range(24)])
        series_params.append((store, product, base, weekend, hour_shape))
        for day_idx in range(49):
            dt = start + timedelta(days=day_idx - 35)
            dow = dt.weekday() + 1
            day_factor = weekend if dow in (6, 7) else 1.0
            latent = rng.poisson(base * day_factor * hour_shape).astype(float)
            # Stockout process is deterministic in its mechanism but randomized by seed.
            stockout = np.zeros(24, dtype=np.int8)
            if day_idx >= 35:
                candidates = np.arange(9, 21)
                if rng.random() < 0.28:
                    chosen = rng.choice(candidates, size=int(rng.integers(1, 5)), replace=False)
                    stockout[chosen] = 1
            observed = latent.copy()
            observed[stockout == 1] = 0.0
            row = {
                "store_id": store, "product_id": product, "dt": dt.isoformat(),
                "sale_amount": float(observed.sum()),
                "hours_sale": observed.tolist(),
                "hours_stock_status": stockout.tolist(),
                "stock_hour6_22_cnt": int(stockout[6:22].sum()),
            }
            if day_idx < 35:
                train_rows.append(row)
            else:
                holdout_rows.append(row)
                truth_rows.extend([
                    {"store_id": store, "product_id": product, "dt": dt.isoformat(),
                     "day_of_week": dow, "hour_of_day": h,
                     "hourly_sales": float(observed[h]), "stock_status": int(stockout[h]),
                     "latent_demand": float(latent[h])}
                    for h in range(24)
                ])
    return pl.DataFrame(train_rows), pl.DataFrame(holdout_rows), pl.DataFrame(truth_rows)


def run(seed: int = 20261130, series_count: int = 120) -> dict:
    train, holdout, truth = make_synthetic(seed, series_count)
    gate = validate_later_holdout("2024-07-02", series_count, holdout)
    train_hourly = (
        train.select("store_id", "product_id", "dt", "hours_sale", "hours_stock_status")
        .with_columns(pl.int_ranges(0, 24).alias("hour_of_day"))
        .explode(["hours_sale", "hours_stock_status", "hour_of_day"])
        .rename({"hours_sale": "hourly_sales", "hours_stock_status": "stock_status"})
        .with_columns(
            pl.col("hour_of_day").cast(pl.Int16),
            pl.col("stock_status").cast(pl.Int8),
            pl.col("dt").str.to_date().dt.weekday().alias("day_of_week"),
        )
    )
    rates = build_hierarchical_hourly_rates(train_hourly)
    scored = score_hourly_with_rates(truth, rates)
    stockout = scored.filter(pl.col("stock_status") == 1)
    if stockout.height == 0:
        raise RuntimeError("Synthetic generator produced no stockout hours")
    errors = stockout.with_columns(
        (pl.col("hour_rate") - pl.col("latent_demand")).alias("_error")
    )
    actual = float(errors["latent_demand"].sum())
    predicted = float(errors["hour_rate"].sum())
    mae = float(errors.select(pl.col("_error").abs().mean()).item())
    rmse = float(np.sqrt(errors.select((pl.col("_error") ** 2).mean()).item()))
    wape = float(100 * errors.select(pl.col("_error").abs().sum()).item() / max(actual, 1e-9))
    return {
        "evidence_type": "SYNTHETIC_STRESS_TEST_NOT_REAL_WORLD_HOLDOUT",
        "seed": seed,
        "series_count": series_count,
        "training_days": 35,
        "holdout_days": gate["later_holdout_days"],
        "holdout_start": gate["later_holdout_start"],
        "holdout_end": gate["later_holdout_end"],
        "holdout_rows": gate["later_holdout_rows"],
        "readiness_contract": gate["status"],
        "known_ground_truth_stockout_hours": stockout.height,
        "true_latent_demand_units_during_stockouts": actual,
        "estimated_demand_units_during_stockouts": predicted,
        "stockout_hour_estimation_mae": mae,
        "stockout_hour_estimation_rmse": rmse,
        "stockout_hour_estimation_wape_pct": wape,
        "interpretation": (
            "This measures recovery under the synthetic data-generating process only. "
            "It does not establish performance on real future data or identify real lost sales."
        ),
    }


if __name__ == "__main__":
    result = run()
    out = Path("artifacts/synthetic_later_holdout_stress_test.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
