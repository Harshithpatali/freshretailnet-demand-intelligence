# Deployed service performance benchmark

Run the **Deployed API and Dashboard Performance Benchmark** workflow from GitHub Actions.

The workflow probes the deployed Render API and Streamlit application, then reads object sizes and ETags from Cloudflare R2. It publishes a JSON report and CSV detail files to the R2 `performance/` prefix. Each published output also receives an immutable copy under the commit/run-scoped `experiment-runs/` prefix.

## Measurements

- First-request latency, reported separately to expose possible Render cold starts.
- Repeat-request p50, p95, minimum and maximum HTTP response times.
- HTTP status codes and response payload byte counts for API health, readiness, overview, model metrics, quantile metrics, filters and a bounded forecast query.
- Initial Streamlit document response latency and byte count.
- Actual R2 object sizes and ETags for the key model, prediction, stockout and inventory artifacts.

## Interpretation

This is a bounded synthetic probe, not a production SLO or load test. Results describe the workflow runner's network path and the measured time window. A free Render instance may cold-start after inactivity, so first-request latency should not be averaged into warm-request latency.

The Streamlit measurement is the initial HTTP document response only. It does not measure browser-side JavaScript execution, Plotly rendering, chart completion or interaction readiness. Those require a browser-based performance run (for example, Playwright) and should be treated as a separate measurement.

R2 object sizes are read using `HEAD` metadata. HTTP response byte counts are measured separately and should not be mistaken for source artifact sizes.

The workflow fails if a required endpoint returns a 5xx/network error or an expected R2 artifact is missing. Inspect the JSON report for exact status codes, latency samples and missing objects before drawing conclusions.
