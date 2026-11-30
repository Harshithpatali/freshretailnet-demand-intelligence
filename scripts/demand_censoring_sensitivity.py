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
    """Run the diagnostic in bounded date batches to avoid a full 100M-row explode."""
    import polars as pl

    bucket = os.getenv("R2_BUCKET")
    if not bucket:
        raise RuntimeError("Missing R2_BUCKET")
    s3 = r2_client()
    batch_days = max(1, int(os.getenv("CENSORING_BATCH_DAYS", "7")))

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

    def date_batches(dates):
        ordered = sorted(dates)
        for offset in range(0, len(ordered), batch_days):
            yield ordered[offset:offset + batch_days]

    def collect_rates(partials, keys, value_name, count_name, rate_name):
        combined = pl.concat(partials, how="vertical")
        return (
            combined.group_by(keys)
            .agg([
                pl.col(value_name).sum().alias("_sum"),
                pl.col(count_name).sum().alias(count_name),
            ])
            .with_columns((pl.col("_sum") / pl.col(count_name)).alias(rate_name))
            .drop("_sum")
        )

    with tempfile.TemporaryDirectory(prefix="frn-censoring-") as td:
        root = Path(td)
        train_path = root / "train.parquet"
        eval_path = root / "eval.parquet"
        print("Downloading source parquet files", flush=True)
        s3.download_file(bucket, "raw/train.parquet", str(train_path))
        s3.download_file(bucket, "raw/eval.parquet", str(eval_path))

        train_scan = pl.scan_parquet(train_path)
        eval_scan = pl.scan_parquet(eval_path)
        required = {
            "store_id", "product_id", "dt", "sale_amount", "hours_sale",
            "hours_stock_status", "stock_hour6_22_cnt",
        }
        for label, scan in (("train", train_scan), ("eval", eval_scan)):
            missing = required - set(scan.collect_schema().names())
            if missing:
                raise RuntimeError(f"{label} parquet missing columns: {sorted(missing)}")

        train_dates = (
            train_scan.select(pl.col("dt").unique().sort())
            .collect(engine="streaming")["dt"].to_list()
        )
        eval_dates = (
            eval_scan.select(pl.col("dt").unique().sort())
            .collect(engine="streaming")["dt"].to_list()
        )
        if not train_dates or not eval_dates:
            raise RuntimeError("Training or evaluation parquet contains no dates")

        series_partials = []
        store_partials = []
        global_partials = []
        train_reconciliation_rows = 0
        series_keys = ["store_id", "product_id", "day_of_week", "hour_of_day"]
        store_keys = ["store_id", "day_of_week", "hour_of_day"]
        global_keys = ["day_of_week", "hour_of_day"]

        train_batch_count = (len(train_dates) + batch_days - 1) // batch_days
        for batch_index, dates in enumerate(date_batches(train_dates), start=1):
            print(
                f"Training rate batch {batch_index}/{train_batch_count}: "
                f"{dates[0]} to {dates[-1]}",
                flush=True,
            )
            daily_batch = (
                train_scan.filter(pl.col("dt").is_in(dates))
                .collect(engine="streaming")
            )
            hourly = expand(daily_batch)
            if hourly.filter(~pl.col("stock_status").is_in([0, 1])).height:
                raise RuntimeError("Training batch contains stock-status values outside 0/1")
            if hourly.group_by(["store_id", "product_id", "dt"]).len().filter(
                pl.col("len") != 24
            ).height:
                raise RuntimeError("Training batch contains rows without exactly 24 hourly slots")
            train_derived = (
                hourly.group_by(["store_id", "product_id", "dt"])
                .agg(
                    (
                        (pl.col("stock_status") == 1)
                        & pl.col("hour_of_day").is_between(6, 21)
                    ).sum().alias("_derived"),
                    pl.col("stock_hour6_22_cnt").first().alias("_source"),
                )
            )
            train_mismatch = train_derived.filter(pl.col("_derived") != pl.col("_source"))
            if train_mismatch.height:
                raise RuntimeError(
                    "Training stock-status coding does not reconcile to "
                    f"stock_hour6_22_cnt in {train_mismatch.height:,} rows; "
                    f"examples={train_mismatch.head(3).to_dicts()}"
                )
            train_reconciliation_rows += train_derived.height
            available = hourly.filter(pl.col("stock_status") == 0)
            for keys, target in (
                (series_keys, series_partials),
                (store_keys, store_partials),
                (global_keys, global_partials),
            ):
                target.append(
                    available.group_by(keys).agg([
                        pl.col("hourly_sales").sum().alias("_sales_sum"),
                        pl.len().alias("_observation_count"),
                    ])
                )
            del daily_batch, hourly, available

        def merge_partials(partials, keys, output_rate, output_count):
            combined = pl.concat(partials, how="vertical")
            return (
                combined.group_by(keys)
                .agg([
                    pl.col("_sales_sum").sum().alias("_sales_sum"),
                    pl.col("_observation_count").sum().alias(output_count),
                ])
                .with_columns(
                    (pl.col("_sales_sum") / pl.col(output_count)).alias(output_rate)
                )
                .drop("_sales_sum")
            )

        series_rates = merge_partials(
            series_partials, series_keys, "series_hour_rate", "series_rate_n"
        )
        store_rates = merge_partials(
            store_partials, store_keys, "store_hour_rate", "store_rate_n"
        )
        global_rates = merge_partials(
            global_partials, global_keys, "global_hour_rate", "global_rate_n"
        )
        rate_tables = (
            series_rates, store_rates, global_rates, 28.0, 56.0
        )
        print(
            "Historical rates fitted: "
            f"{series_rates.height:,} series cells, "
            f"{store_rates.height:,} store cells, "
            f"{global_rates.height:,} global cells",
            flush=True,
        )

        daily_frames = []
        validation_partials = []
        reconciliation_rows = 0
        eval_batch_count = (len(eval_dates) + batch_days - 1) // batch_days
        for batch_index, dates in enumerate(date_batches(eval_dates), start=1):
            print(
                f"Scoring evaluation batch {batch_index}/{eval_batch_count}: "
                f"{dates[0]} to {dates[-1]}",
                flush=True,
            )
            daily_batch = (
                eval_scan.filter(pl.col("dt").is_in(dates))
                .collect(engine="streaming")
            )
            hourly = expand(daily_batch)
            invalid = hourly.filter(~pl.col("stock_status").is_in([0, 1])).height
            if invalid:
                raise RuntimeError(
                    f"Evaluation batch contains {invalid:,} stock-status values outside 0/1"
                )

            # Reconcile source count before interpreting status code 1 as stockout.
            derived = (
                hourly.group_by(["store_id", "product_id", "dt"])
                .agg(
                    (
                        (pl.col("stock_status") == 1)
                        & pl.col("hour_of_day").is_between(6, 21)
                    ).sum().alias("_derived"),
                    pl.col("stock_hour6_22_cnt").first().alias("_source"),
                )
            )
            mismatch = derived.filter(pl.col("_derived") != pl.col("_source"))
            if mismatch.height:
                raise RuntimeError(
                    "Evaluation stock-status coding does not reconcile to "
                    f"stock_hour6_22_cnt in {mismatch.height:,} rows; "
                    f"examples={mismatch.head(3).to_dicts()}"
                )
            reconciliation_rows += derived.height

            scored = score_hourly_with_rates(hourly, rate_tables)
            known = (
                scored.filter(pl.col("stock_status") == 0)
                .with_columns(
                    (pl.col("hour_rate") - pl.col("hourly_sales")).alias("_error")
                )
            )
            validation_partials.append(
                known.group_by("hour_of_day").agg([
                    pl.len().alias("rows"),
                    pl.col("hourly_sales").sum().alias("actual_sum"),
                    pl.col("hour_rate").sum().alias("prediction_sum"),
                    pl.col("_error").abs().sum().alias("absolute_error_sum"),
                    pl.col("_error").pow(2).sum().alias("squared_error_sum"),
                    pl.col("_error").sum().alias("error_sum"),
                    (pl.col("global_fallback").cast(pl.Int64).sum()).alias("fallback_rows"),
                ])
            )
            daily_hourly = (
                scored.group_by(["store_id", "product_id", "dt"])
                .agg([
                    pl.len().alias("hourly_slots"),
                    (pl.col("stock_status") == 1).sum().alias("stockout_hours_24"),
                    (
                        (pl.col("stock_status") == 1)
                        & pl.col("hour_of_day").is_between(6, 21)
                    ).sum().alias("stockout_hours_06_21"),
                    pl.col("expected_lost_sales_hour").sum().alias("expected_lost_sales_proxy"),
                    (
                        pl.col("global_fallback") & (pl.col("stock_status") == 1)
                    ).sum().alias("global_fallback_stockout_slots"),
                ])
            )
            observed = daily_batch.select(
                "store_id", "product_id", "dt",
                pl.col("sale_amount").cast(pl.Float64).alias("observed_sales"),
            )
            daily = (
                daily_hourly.join(
                    observed, on=["store_id", "product_id", "dt"], how="inner"
                )
                .collect(engine="streaming")
                if isinstance(daily_hourly, pl.LazyFrame)
                else daily_hourly.join(
                    observed, on=["store_id", "product_id", "dt"], how="inner"
                )
            )
            if daily.filter(pl.col("hourly_slots") != 24).height:
                raise RuntimeError(
                    "Expected exactly 24 hourly slots per store-product-date"
                )
            daily_frames.append(daily.to_pandas())
            del daily_batch, hourly, scored, known, daily_hourly, observed, daily

        daily = pd.concat(daily_frames, ignore_index=True)
        daily = apply_sensitivity(daily)
        daily["stockout_bucket"] = exposure_bucket(daily["stockout_hours_06_21"])

        validation = (
            pl.concat(validation_partials, how="vertical")
            .group_by("hour_of_day")
            .agg([
                pl.col("rows").sum(),
                pl.col("actual_sum").sum(),
                pl.col("prediction_sum").sum(),
                pl.col("absolute_error_sum").sum(),
                pl.col("squared_error_sum").sum(),
                pl.col("error_sum").sum(),
                pl.col("fallback_rows").sum(),
            ])
            .sort("hour_of_day")
            .to_pandas()
        )
        validation["mean_actual"] = validation["actual_sum"] / validation["rows"]
        validation["mean_prediction"] = validation["prediction_sum"] / validation["rows"]
        validation["mae"] = validation["absolute_error_sum"] / validation["rows"]
        validation["bias"] = validation["error_sum"] / validation["rows"]
        validation["global_fallback_rate"] = validation["fallback_rows"] / validation["rows"]
        validation_actual_units = float(validation["actual_sum"].sum())
        validation_prediction_units = float(validation["prediction_sum"].sum())
        validation_error_sum = float(validation["error_sum"].sum())
        validation_abs_error = float(validation["absolute_error_sum"].sum())
        validation_sq_error = float(validation["squared_error_sum"].sum())
        validation_rows = int(validation["rows"].sum())
        reconstruction_validation = {
            "method": "out-of-time pseudo-censoring on evaluation hours known to be in stock",
            "rows": validation_rows,
            "hourly_mae": float(validation_abs_error / max(validation_rows, 1)),
            "hourly_rmse": float(np.sqrt(validation_sq_error / max(validation_rows, 1))),
            "hourly_wape_pct": float(100 * validation_abs_error / max(abs(validation_actual_units), 1e-9)),
            "hourly_bias_pct": float(100 * validation_error_sum / max(validation_actual_units, 1e-9)),
            "global_fallback_rate_pct": float(
                100 * validation["fallback_rows"].sum() / max(validation_rows, 1)
            ),
            "actual_units": validation_actual_units,
            "predicted_units": validation_prediction_units,
            "interpretation": (
                "Training-only hierarchical weekday-hour rates predict later evaluation "
                "slots marked in stock. This validates observed-sales reconstruction, not "
                "latent demand during actual stockouts."
            ),
            "limitation": (
                "Unobserved demand during stockouts is not available for direct validation; "
                "these estimates remain assumption-driven sensitivity proxies."
            ),
        }

        bucket_summary = (
            daily.groupby("stockout_bucket", observed=True)
            .agg(
                rows=("observed_sales", "size"),
                mean_stockout_hours_06_22=("stockout_hours_06_21", "mean"),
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
            "batch_days": batch_days,
            "stock_status_encoding": {"0": "available", "1": "out_of_stock"},
            "encoding_validation": (
                "status code 1 count in hourly indices 6..21 reconciled exactly "
                "to stock_hour6_22_cnt"
            ),
            "rate_estimator": (
                "training-only hierarchical weekday-hour means; store-product rates "
                "shrink toward store rates with 28 prior observations, and store rates "
                "shrink toward global weekday-hour rates with 56 prior observations"
            ),
            "pseudo_censoring_validation": "out-of-time evaluation hours known to be in stock",
            "sensitivity_multipliers": {"lower": 0.5, "central": 1.0, "upper": 1.5},
        }
        provenance = build_provenance(
            "Demand Censoring Reconstruction Validation",
            {"raw/train.parquet": train_path, "raw/eval.parquet": eval_path},
            str(min(eval_dates)), str(max(eval_dates)),
            configuration, outputs=output_keys,
        )
        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance,
            "reconstruction_validation": reconstruction_validation,
            "stock_status_encoding_reconciliation": {
                "encoding": configuration["stock_status_encoding"],
                "validated_against": "stock_hour6_22_cnt",
                "reconciled_training_daily_rows": train_reconciliation_rows,
                "reconciled_evaluation_daily_rows": reconciliation_rows,
                "result": "all training and evaluation daily rows reconciled exactly",
            },
            "reference_split": "raw/train.parquet, in-stock hourly observations only",
            "evaluation_split": "raw/eval.parquet",
            "evaluation_rows": int(len(daily)),
            "evaluation_start": str(min(eval_dates)),
            "evaluation_end": str(max(eval_dates)),
            "observed_sales_units": float(daily["observed_sales"].sum()),
            "expected_lost_sales_proxy_units": float(daily["expected_lost_sales_proxy"].sum()),
            "stockout_affected_row_rate_pct": float(
                100 * (daily["stockout_hours_06_21"] > 0).mean()
            ),
            "global_fallback_stockout_slots": int(
                daily["global_fallback_stockout_slots"].sum()
            ),
            "sensitivity_multipliers": {"lower": 0.5, "central": 1.0, "upper": 1.5},
            "estimate_label": (
                "assumption-driven stockout-hour rate-imputation sensitivity proxy; "
                "not identified lost sales"
            ),
            "interpretation": (
                "Counterfactual sales are sensitivity scenarios, not identified demand. "
                "The central proxy imputes out-of-stock hours using hierarchical "
                "training-only weekday-hour rates. It assumes in-stock rates are "
                "representative of out-of-stock hours."
            ),
            "limitations": [
                "In-stock sales rates may differ systematically from demand during stockouts.",
                "Within-hour demand, substitutions, promotions and price responses are not observed.",
                "A missing-sales proxy is not a causal lost-sales estimate or validated demand label.",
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
        validation.to_csv(validation_path, index=False)
        summary_path.write_text(json.dumps(summary, indent=2, default=str))
        print("Prepared outputs; beginning verified R2 publication", flush=True)
        uploads = [
            (daily_path, output_keys[0], "text/csv"),
            (bucket_path, output_keys[1], "text/csv"),
            (validation_path, output_keys[2], "text/csv"),
            (summary_path, output_keys[3], "application/json"),
        ]
        for path, key, content_type in uploads:
            destinations = upload_versioned_artifact(
                s3, bucket, path, key, content_type, provenance
            )
            print(
                f"Published stable and immutable copies: {destinations[0]} ; "
                f"{destinations[1]}",
                flush=True,
            )
        manifest_path = root / "demand_censoring_manifest.json"
        manifest_path.write_text(json.dumps(provenance, indent=2, sort_keys=True))
        upload_versioned_artifact(
            s3, bucket, manifest_path,
            "diagnostics/demand-censoring/demand_censoring_manifest.json",
            "application/json", provenance,
        )
        print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
