"""Tests for the deployed performance probe's aggregation logic."""
from scripts.benchmark_deployed_service import benchmark_target, percentile


def test_percentile_interpolates_between_observations():
    assert percentile([10.0, 20.0, 30.0, 40.0], 0.5) == 25.0
    assert percentile([], 0.95) is None


def test_benchmark_keeps_first_request_separate_from_warm_repeats(monkeypatch):
    responses = iter([
        {"status_code": 503, "response_ms": 900.0, "response_bytes": 12, "error": "cold start"},
        {"status_code": 200, "response_ms": 120.0, "response_bytes": 100, "error": None},
        {"status_code": 200, "response_ms": 100.0, "response_bytes": 110, "error": None},
        {"status_code": 200, "response_ms": 140.0, "response_bytes": 90, "error": None},
    ])
    monkeypatch.setattr(
        "scripts.benchmark_deployed_service.probe",
        lambda url, timeout: next(responses),
    )
    result = benchmark_target("api_health", "https://example.test/health", 3, 10.0)
    assert result["first_request"]["status_code"] == 503
    assert result["repeat_p50_ms"] == 120.0
    assert result["repeat_p95_ms"] == 138.0
    assert result["successful_repeats"] == 3
