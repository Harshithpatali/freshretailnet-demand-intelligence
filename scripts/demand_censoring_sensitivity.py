"""Availability-exposure demand-censoring sensitivity diagnostic.

Estimates a deliberately assumption-driven range for sales potentially missed
during observed out-of-stock hours. This is NOT causal lost-sales estimation.
Hourly rates are learned only from the historical training split.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.artifact_provenance import build_provenance, upload_versioned_artifact


def apply_sensitivity(daily: pd.DataFrame, low_multiplier: float = 0.5,
                      high_multiplier: float = 1.5) -> pd.DataFrame:
    """Build transparent lower/central/upper scenarios around a missing-sales proxy."""
    if not 0 <= low_multiplier <= 1 or high_multiplier < 1:
        raise ValueError("Require 0 <= low_multiplier <= 1 and high_multiplier >= 1")
    result = daily.copy()
    observed = result["observed_sales"].clip(lower=0)
    missing_proxy = result["expected_lost_sales_proxy"].clip(lower=0)
    result["counterfactual_sales_lower"] = observed + low_multiplier * missing_proxy
    result["counterfactual_sales_central"] = observed + missing_proxy
    result["counterfactual_sales_upper"] = observed + high_multiplier * missing_proxy
    result["imputed_share_central_pct"] = (
        100 * missing_proxy / result["counterfactual_sales_central"].clip(lower=1e-9)
    )
    return result


def exposure_bucket(values: pd.Series) -> pd.Series:
    return pd.cut(
        values,
        bins=[-1, 0, 2, 5, 9, 15, 16],
        labels=["no_stockout", "1-2_hours", "3-5_hours", "6-9_hours", "10-15_hours", "16_hours"],
        include_lowest=True,
    )


def build_hierarchical_hourly_rates(train_hourly, series_prior_hours=28.0, store_prior_hours=56.0):
    """Fit weekday-hour in-stock rates with hierarchical shrinkage, using training data only."""
    import polars as pl

    available = train_hourly.filter(pl.col("stock_status") == 0)
    keys = ["day_of_week", "hour_of_day"]
    series = available.group_by(["store_id", "product_id", *keys]).agg(
        pl.col("hourly_sales").mean().alias("series_hour_rate"),
        pl.len().alias("series_rate_n"),
    )
    store = available.group_by(["store_id", *keys]).agg(
        pl.col("hourly_sales").mean().alias("store_hour_rate"),
        pl.len().alias("store_rate_n"),
    )
    global_rates = available.group_by(keys).agg(
        pl.col("hourly_sales").mean().alias("global_hour_rate")
    )
    return series, store, global_rates, float(series_prior_hours), float(store_prior_hours)


def score_hourly_with_rates(hourly, tables):
    """Apply frozen historical rates to scored rows; no target-hour sales enter the estimate."""
    import polars as pl

    series, store, global_rates, series_prior, store_prior = tables
    scored = (
        hourly.join(series, on=["store_id", "product_id", "day_of_week", "hour_of_day"], how="left")
        .join(store, on=["store_id", "day_of_week", "hour_of_day"], how="left")
        .join(global_rates, on=["day_of_week", "hour_of_day"], how="left")
        .with_columns([
            (pl.col("series_rate_n").fill_null(0) /
             (pl.col("series_rate_n").fill_null(0) + series_prior)).alias("_series_weight"),
            (pl.col("store_rate_n").fill_null(0) /
             (pl.col("store_rate_n").fill_null(0) + store_prior)).alias("_store_weight"),
        ])
        .with_columns(
            pl.when(pl.col("store_hour_rate").is_not_null())
            .then(
                pl.col("_store_weight") * pl.col("store_hour_rate")
                + (1.0 - pl.col("_store_weight")) * pl.col("global_hour_rate").fill_null(0.0)
            )
            .otherwise(pl.col("global_hour_rate").fill_null(0.0))
            .alias("_store_shrunk_rate")
        )
        .with_columns([
            pl.when(pl.col("series_hour_rate").is_not_null())
            .then(
                pl.col("_series_weight") * pl.col("series_hour_rate")
                + (1.0 - pl.col("_series_weight")) * pl.col("_store_shrunk_rate")
            )
            .otherwise(pl.col("_store_shrunk_rate"))
            .alias("hour_rate"),
            (
                pl.col("series_hour_rate").is_null()
                & pl.col("store_hour_rate").is_null()
                & pl.col("global_hour_rate").is_not_null()
            ).alias("global_fallback"),
        ])
        .with_columns(
            pl.when(pl.col("stock_status") == 1)
            .then(pl.col("hour_rate"))
            .otherwise(0.0)
            .alias("expected_lost_sales_hour")
        )
    )
    return scored.drop(["_series_weight", "_store_weight", "_store_shrunk_rate"])


def r2_client():
    required = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError(f"Missing R2 environment variables: {missing}")
    return boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(signature_version="s3v4", retries={"max_attempts": 5, "mode": "standard"}),
    )


def main():
    import polars as pl

    bucket = os.getenv("R2_BUCKET")
    if not bucket:
        raise RuntimeError("Missing R2_BUCKET")
    s3 = r2_client()
    with tempfile.TemporaryDirectory(prefix="frn-censoring-") as td:
        root = Path(td)
        train_path = root / "train.parquet"
        eval_path = root / "eval.parquet"
        s3.download_file(bucket, "raw/train.parquet", str(train_path))
        s3.download_file(bucket, "raw/eval.parquet", str(eval_path))
        train = pl.read_parquet(train_path)
        evaluation = pl.read_parquet(eval_path)
        required = {"store_id", "product_id", "dt", "sale_amount", "hours_sale", "hours_stock_status", "stock_hour6_22_cnt"}
        for label, frame in (("train", train), ("eval", evaluation)):
            missing = required - set(frame.columns)
            if missing:
                raise RuntimeError(f"{label} parquet missing columns: {sorted(missing)}")

        def expand(frame):
            return (
                frame.select(
                    "store_id", "product_id", "dt", "sale_amount",
                    "hours_sale", "hours_stock_status", "stock_hour6_22_cnt",
                )
                .with_columns(
                    pl.int_ranges(0, pl.col("hours_sale").list.len()).alias("hour_of_day")
                )
                .explode(["hours_sale", "hours_stock_status", "hour_of_day"])
                .rename({"hours_sale": "hourly_sales", "hours_stock_status": "stock_status"})
                .with_columns(
                    pl.col("hour_of_day").cast(pl.Int16),
                    pl.col("stock_status").cast(pl.Int8),
                    pl.col("hourly_sales").cast(pl.Float64),
                    pl.col("dt").str.to_date(strict=False).dt.weekday().alias("day_of_week"),
                )
            )

        train_hourly = expand(train)
        eval_hourly = expand(evaluation)
        invalid = train_hourly.filter(~pl.col("stock_status").is_in([0, 1])).height
        invalid += eval_hourly.filter(~pl.col("stock_status").is_in([0, 1])).height
        if invalid:
            raise RuntimeError(f"Found {invalid:,} stock-status slots outside 0/1 encoding")

        # Validate the assumed coding: 1 = out of stock and hours 6..21
        # reconcile exactly to the source's independent 16-hour count.
        def verify_status_encoding(hourly, label):
            derived = (
                hourly.group_by(["store_id", "product_id", "dt"])
                .agg(
                    ((pl.col("stock_status") == 1) & pl.col("hour_of_day").is_between(6, 21))
                    .sum().alias("derived_stockout_hours_06_22"),
                    pl.col("stock_hour6_22_cnt").first().alias("source_stockout_hours_06_22"),
                )
            )
            mismatch = derived.filter(
                pl.col("derived_stockout_hours_06_22") != pl.col("source_stockout_hours_06_22")
            )
            if mismatch.height:
                raise RuntimeError(
                    f"{label}: hourly status coding does not reconcile to stock_hour6_22_cnt "
                    f"for {mismatch.height:,} rows; examples={mismatch.head(5).to_dicts()}"
                )
            print(f"{label}: stock status reconciled for {derived.height:,} daily rows")

        verify_status_encoding(train_hourly, "train")
        verify_status_encoding(eval_hourly, "evaluation")

        # Fit weekday-hour rates from training in-stock slots only.
        rate_tables = build_hierarchical_hourly_rates(train_hourly)
        scored = score_hourly_with_rates(eval_hourly, rate_tables)
        # Out-of-time pseudo-censoring validation. Treat later evaluation
        # hours labelled in-stock as if sales had been hidden, predict them
        # with training-only rates, and compare predictions to observed sales.
        # This tests proxy accuracy on known demand, not latent demand in real
        # stockout hours.
        known_in_stock = (
            scored.filter(pl.col("stock_status") == 0)
            .select("hour_of_day", "hourly_sales", "hour_rate", "global_fallback")
        )
        validation_actual = known_in_stock["hourly_sales"].to_numpy().astype(float)
        validation_prediction = known_in_stock["hour_rate"].to_numpy().astype(float)
        validation_error = validation_prediction - validation_actual
        validation_denom = max(float(np.abs(validation_actual).sum()), 1e-9)
        reconstruction_validation = {
            "method": "out-of-time pseudo-censoring on evaluation hours known to be in stock",
            "rows": int(len(validation_actual)),
            "hourly_mae": float(np.abs(validation_error).mean()),
            "hourly_rmse": float(np.sqrt(np.square(validation_error).mean())),
            "hourly_wape_pct": float(100 * np.abs(validation_error).sum() / validation_denom),
            "hourly_bias_pct": float(100 * validation_error.sum() / max(float(validation_actual.sum()), 1e-9)),
            "global_fallback_rate_pct": float(known_in_stock["global_fallback"].mean() * 100),
            "actual_units": float(validation_actual.sum()),
            "predicted_units": float(validation_prediction.sum()),
            "interpretation": (
                "Training-only store-product-hour and global-hour rates predict later "
                "evaluation slots where the source marks the item in stock. Their observed "
                "hourly sales are treated as pseudo-hidden values for validation."
            ),
            "limitation": (
                "This validates prediction of observed sales in available hours. It does not "
                "validate latent demand during stockouts because the unobserved counterfactual "
                "is never observed; it cannot establish true lost sales."
            ),
        }
        validation_by_hour = (
            known_in_stock.with_columns((pl.col("hour_rate") - pl.col("hourly_sales")).alias("error"))
            .group_by("hour_of_day")
            .agg([
                pl.len().alias("rows"),
                pl.col("hourly_sales").mean().alias("mean_actual"),
                pl.col("hour_rate").mean().alias("mean_prediction"),
                pl.col("error").abs().mean().alias("mae"),
                pl.col("error").mean().alias("bias"),
                pl.col("global_fallback").mean().alias("global_fallback_rate"),
            ])
            .sort("hour_of_day")
            .to_pandas()
        )

        daily_hourly = (
            scored.group_by(["store_id", "product_id", "dt"])
            .agg([
                pl.len().alias("hourly_slots"),
                (pl.col("stock_status") == 1).sum().alias("stockout_hours_24"),
                ((pl.col("stock_status") == 1) & pl.col("hour_of_day").is_between(6, 21)).sum()
                    .alias("stockout_hours_06_21"),
                pl.col("expected_lost_sales_hour").sum().alias("expected_lost_sales_proxy"),
                (pl.col("global_fallback") & (pl.col("stock_status") == 1)).sum()
                    .alias("global_fallback_stockout_slots"),
            ])
        )
        observed = evaluation.select(
            "store_id", "product_id", "dt",
            pl.col("sale_amount").cast(pl.Float64).alias("observed_sales"),
        )
        daily = daily_hourly.join(observed, on=["store_id", "product_id", "dt"], how="inner").to_pandas()
        if not (daily["hourly_slots"] == 24).all():
            raise RuntimeError("Expected 24 hourly slots per store-product-date; inspect source vector lengths")
        daily = apply_sensitivity(daily)
        daily["stockout_bucket"] = exposure_bucket(daily["stockout_hours_06_21"])
        bucket_summary = (
            daily.groupby("stockout_bucket", observed=True)
            .agg(
                rows=("observed_sales", "size"),
                mean_stockout_hours_06_21=("stockout_hours_06_21", "mean"),
                observed_sales_units=("observed_sales", "sum"),
                expected_lost_sales_proxy_units=("expected_lost_sales_proxy", "sum"),
                counterfactual_sales_lower_units=("counterfactual_sales_lower", "sum"),
                counterfactual_sales_central_units=("counterfactual_sales_central", "sum"),
                counterfactual_sales_upper_units=("counterfactual_sales_upper", "sum"),
                mean_imputed_share_central_pct=("imputed_share_central_pct", "mean"),
                global_fallback_slots=("global_fallback_stockout_slots", "sum"),
            )
            .reset_index()
        )
        output_keys = [
            "diagnostics/demand-censoring/demand_censoring_sensitivity_daily.csv",
            "diagnostics/demand-censoring/demand_censoring_sensitivity_by_bucket.csv",
            "diagnostics/demand-censoring/demand_censoring_reconstruction_validation_by_hour.csv",
            "diagnostics/demand-censoring/demand_censoring_sensitivity.json",
        ]
        configuration = {
            "stock_status_encoding": {"0": "available", "1": "out_of_stock"},
            "encoding_validation": "status code 1 count in hourly indices 6..21 reconciled exactly to stock_hour6_22_cnt",
            "rate_estimator": (
                "training-only hierarchical weekday-hour means; store-product rates shrink "
                "toward store rates with 28 prior observations, and store rates shrink toward "
                "global weekday-hour rates with 56 prior observations"
            ),
            "pseudo_censoring_validation": "out-of-time evaluation hours known to be in stock",
            "sensitivity_multipliers": {"lower": 0.5, "central": 1.0, "upper": 1.5},
        }
        provenance = build_provenance(
            "Demand Censoring Reconstruction Validation",
            {"raw/train.parquet": train_path, "raw/eval.parquet": eval_path},
            str(evaluation["dt"].min()), str(evaluation["dt"].max()),
            configuration, outputs=output_keys,
        )
        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance,
            "reconstruction_validation": reconstruction_validation,
            "stock_status_encoding_reconciliation": {
                "encoding": configuration["stock_status_encoding"],
                "validated_against": "stock_hour6_22_cnt",
                "result": "all train and evaluation daily rows reconciled exactly",
            },
            "reference_split": "raw/train.parquet, in-stock hourly observations only",
            "evaluation_split": "raw/eval.parquet",
            "evaluation_rows": int(len(daily)),
            "evaluation_start": str(evaluation["dt"].min()),
            "evaluation_end": str(evaluation["dt"].max()),
            "observed_sales_units": float(daily["observed_sales"].sum()),
            "expected_lost_sales_proxy_units": float(daily["expected_lost_sales_proxy"].sum()),
            "stockout_affected_row_rate_pct": float(100 * (daily["stockout_hours_06_21"] > 0).mean()),
            "global_fallback_stockout_slots": int(daily["global_fallback_stockout_slots"].sum()),
            "sensitivity_multipliers": {"lower": 0.5, "central": 1.0, "upper": 1.5},
            "estimate_label": "assumption-driven stockout-hour rate-imputation sensitivity proxy; not lost sales",
            "interpretation": (
                "Counterfactual sales are sensitivity scenarios, not identified demand. "
                "The central proxy imputes each out-of-stock hour using the historical "
                "training-split mean hourly sales for the same store-product-hour; when "
                "unavailable it falls back to the global hour mean. It assumes in-stock "
                "hourly rates are representative of out-of-stock hours."
            ),
            "limitations": [
                "In-stock sales rates may differ systematically from demand during stockouts.",
                "Within-hour demand, substitutions, promotions and price responses are not observed.",
                "A missing-sales proxy is not a causal lost-sales estimate or a validated demand label.",
                "The diagnostic is retrospective and must not be used as a training target without independent validation.",
                "Status encoding is assumed to follow the documented 0=available, 1=out-of-stock convention.",
            ],
        }
        daily_path = root / "demand_censoring_sensitivity_daily.csv"
        bucket_path = root / "demand_censoring_sensitivity_by_bucket.csv"
        validation_path = root / "demand_censoring_reconstruction_validation_by_hour.csv"
        summary_path = root / "demand_censoring_sensitivity.json"
        daily.to_csv(daily_path, index=False)
        bucket_summary.to_csv(bucket_path, index=False)
        validation_by_hour.to_csv(validation_path, index=False)
        summary_path.write_text(json.dumps(summary, indent=2, default=str))
        uploads = [
            (daily_path, output_keys[0], "text/csv"),
            (bucket_path, output_keys[1], "text/csv"),
            (validation_path, output_keys[2], "text/csv"),
            (summary_path, output_keys[3], "application/json"),
        ]
        for path, key, content_type in uploads:
            destinations = upload_versioned_artifact(s3, bucket, path, key, content_type, provenance)
            print(f"Published stable and immutable copies: {destinations[0]} ; {destinations[1]}")
        manifest_path = root / "demand_censoring_manifest.json"
        manifest_path.write_text(json.dumps(provenance, indent=2, sort_keys=True))
        upload_versioned_artifact(
            s3, bucket, manifest_path,
            "diagnostics/demand-censoring/demand_censoring_manifest.json",
            "application/json", provenance,
        )
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
