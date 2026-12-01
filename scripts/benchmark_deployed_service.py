"""Measure deployed API and Streamlit HTTP performance plus published R2 artifact sizes.

This is an external synthetic probe. Streamlit timing measures the initial HTTP
document response, not browser-side chart rendering or full interactive readiness.
"""
from __future__ import annotations

import csv
import json
import os
import statistics
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config

from scripts.artifact_provenance import build_provenance, upload_versioned_artifact

API_ENDPOINTS = (
    ("api_health", "/health"),
    ("api_readiness", "/ready"),
    ("api_overview", "/api/v1/overview"),
    ("api_model_metrics", "/api/v1/model-metrics"),
    ("api_quantile_metrics", "/api/v1/quantile-metrics"),
    ("api_filters", "/api/v1/filters"),
    ("api_forecasts_50", "/api/v1/forecasts?limit=50"),
)
ARTIFACT_KEYS = (
    "model-artifacts/metrics.json",
    "quantile-model-artifacts/quantile_metrics.json",
    "quantile-model-artifacts/evaluation_quantile_predictions.csv",
    "diagnostics/stockout/stockout_diagnostics.json",
    "inventory-simulation-artifacts/inventory_simulation_summary.json",
    "inventory-scenario-artifacts/inventory_scenario_summary.json",
)


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return round(ordered[lower] * (1 - fraction) + ordered[upper] * fraction, 3)


def probe(url: str, timeout: float) -> dict:
    request = urllib.request.Request(
        url, headers={"User-Agent": "freshretailnet-performance-probe/1.0"}
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            elapsed = (time.perf_counter() - started) * 1000
            return {
                "status_code": int(response.status),
                "response_ms": round(elapsed, 3),
                "response_bytes": len(body),
                "content_type": response.headers.get("Content-Type"),
                "error": None,
            }
    except urllib.error.HTTPError as exc:
        body = exc.read()
        elapsed = (time.perf_counter() - started) * 1000
        return {
            "status_code": int(exc.code),
            "response_ms": round(elapsed, 3),
            "response_bytes": len(body),
            "content_type": exc.headers.get("Content-Type") if exc.headers else None,
            "error": str(exc),
        }
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        elapsed = (time.perf_counter() - started) * 1000
        return {
            "status_code": None,
            "response_ms": round(elapsed, 3),
            "response_bytes": 0,
            "content_type": None,
            "error": str(exc),
        }


def benchmark_target(name: str, url: str, repeats: int, timeout: float) -> dict:
    # Keep the first request distinct: it may include a cold start or cache fill.
    first = probe(url, timeout)
    samples = [probe(url, timeout) for _ in range(repeats)]
    latencies = [x["response_ms"] for x in samples if x["status_code"] is not None]
    return {
        "target": name,
        "url": url,
        "first_request": first,
        "repeat_count": repeats,
        "successful_repeats": sum(
            1 for x in samples if x["status_code"] is not None and x["status_code"] < 500
        ),
        "repeat_p50_ms": percentile(latencies, 0.50),
        "repeat_p95_ms": percentile(latencies, 0.95),
        "repeat_min_ms": round(min(latencies), 3) if latencies else None,
        "repeat_max_ms": round(max(latencies), 3) if latencies else None,
        "repeat_mean_response_bytes": round(
            statistics.mean([x["response_bytes"] for x in samples]), 1
        ) if samples else 0,
        "repeat_status_codes": [x["status_code"] for x in samples],
        "repeat_errors": [x["error"] for x in samples if x["error"]],
    }


def main() -> None:
    api = os.environ["API_BASE_URL"].rstrip("/")
    dashboard = os.environ["DASHBOARD_BASE_URL"].rstrip("/")
    bucket = os.environ["R2_BUCKET"]
    repeats = max(3, min(int(os.getenv("BENCHMARK_REPEATS", "7")), 20))
    timeout = max(5.0, float(os.getenv("BENCHMARK_TIMEOUT_SECONDS", "120")))
    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
        config=Config(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"}),
    )

    targets = [
        benchmark_target(name, f"{api}{path}", repeats, timeout)
        for name, path in API_ENDPOINTS
    ]
    targets.append(
        benchmark_target("streamlit_initial_document", dashboard, repeats, timeout)
    )

    artifact_sizes = []
    for key in ARTIFACT_KEYS:
        try:
            head = s3.head_object(Bucket=bucket, Key=key)
            artifact_sizes.append({
                "key": key,
                "exists": True,
                "bytes": int(head["ContentLength"]),
                "etag": str(head.get("ETag", "")).strip('"'),
                "last_modified": head.get("LastModified").isoformat()
                if head.get("LastModified") else None,
            })
        except Exception as exc:  # report missing/denied objects without hiding them
            artifact_sizes.append({"key": key, "exists": False, "error": str(exc)})

    snapshot = {
        "bucket": bucket,
        "objects": artifact_sizes,
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with tempfile.TemporaryDirectory(prefix="frn-deployed-benchmark-") as td:
        root = Path(td)
        snapshot_path = root / "artifact_snapshot.json"
        snapshot_path.write_text(json.dumps(snapshot, indent=2, default=str))
        successful_period = datetime.now(timezone.utc).date().isoformat()
        configuration = {
            "api_base_url": api,
            "dashboard_base_url": dashboard,
            "repeat_count": repeats,
            "timeout_seconds": timeout,
            "api_endpoints": list(API_ENDPOINTS),
            "dashboard_measurement": (
                "Initial Streamlit HTTP document response only; not browser rendering, "
                "chart completion, or client-side interaction readiness."
            ),
            "artifact_size_source": "Cloudflare R2 HEAD metadata (ContentLength and ETag)",
        }
        outputs = [
            "performance/deployed_service_benchmark.json",
            "performance/deployed_service_benchmark_targets.csv",
            "performance/deployed_service_benchmark_artifacts.csv",
        ]
        provenance = build_provenance(
            "Deployed API and Dashboard Performance Benchmark",
            {"r2_artifact_snapshot_metadata": snapshot_path},
            successful_period,
            successful_period,
            configuration,
            outputs,
        )
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "provenance": provenance,
            "targets": targets,
            "r2_artifact_sizes": artifact_sizes,
            "interpretation": [
                "The first request is reported separately because a sleeping free-tier service may cold-start.",
                "Repeat p50/p95 values describe this probe window and are not a long-term SLO.",
                "Streamlit measurement is the initial HTTP document response, not browser-side chart rendering.",
                "Artifact sizes are read from R2 object metadata; response_bytes are measured HTTP payload sizes.",
            ],
        }
        report_path = root / "deployed_service_benchmark.json"
        target_path = root / "deployed_service_benchmark_targets.csv"
        artifact_path = root / "deployed_service_benchmark_artifacts.csv"
        report_path.write_text(json.dumps(report, indent=2, default=str))
        with target_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "target", "url", "repeat_count", "successful_repeats",
                "repeat_p50_ms", "repeat_p95_ms", "repeat_min_ms",
                "repeat_max_ms", "repeat_mean_response_bytes", "repeat_status_codes",
            ])
            writer.writeheader()
            for row in targets:
                writer.writerow({**row, "repeat_status_codes": json.dumps(row["repeat_status_codes"])})
        with artifact_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "key", "exists", "bytes", "etag", "last_modified", "error"
            ])
            writer.writeheader()
            writer.writerows(artifact_sizes)

        for path, key, content_type in (
            (report_path, outputs[0], "application/json"),
            (target_path, outputs[1], "text/csv"),
            (artifact_path, outputs[2], "text/csv"),
        ):
            upload_versioned_artifact(s3, bucket, path, key, content_type, provenance)

        failures = [
            row for row in targets
            if row["first_request"]["status_code"] is None
            or row["first_request"]["status_code"] >= 500
            or any(code is None or code >= 500 for code in row["repeat_status_codes"])
        ]
        missing_artifacts = [x["key"] for x in artifact_sizes if not x["exists"]]
        print(json.dumps(report, indent=2, default=str))
        if failures:
            raise RuntimeError(f"Performance probe encountered failed targets: {[x['target'] for x in failures]}")
        if missing_artifacts:
            raise RuntimeError(f"Expected R2 benchmark artifacts are missing: {missing_artifacts}")


if __name__ == "__main__":
    main()
