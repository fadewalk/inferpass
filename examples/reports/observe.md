# inferpass observe — WORSE

- metrics: `examples/metrics-snapshot.txt`
- expected: `examples/qwen3-32b-h100.yaml` (plan)
- window: 3,600s (process lifetime)
- tolerance: ±10%

## Predicted vs observed

| metric | expected | observed | delta | verdict |
|---|---|---|---|---|
| TTFT p95 (ms) | 362.74 | 419.51 | +15.7% | WORSE |
| TPOT p95 (ms) | 27.44 | 28.12 | +2.5% | MATCH |
| $/1M output tokens | 0.12 | 0.12 | +1.8% | MATCH |

## SLO attainment

| constraint | requests |
|---|---|
| TTFT ≤ 800 ms | 99.58% |
| TPOT ≤ 50 ms | 100.00% |
| both (lower bound) | 99.58% |
| both (upper bound) | 99.58% |

Declared target: **99.0%**. Within the bounds above this observation **meets** it.

## Service state

- running 165, waiting 0, KV cache 83%

## What this means

The service is outside tolerance of what `plan` promised. Check the plan's efficiency factors against a measured run before blaming the deployment: `prefill_efficiency` and `decode_efficiency` are calibration parameters, not hardware constants. If they were never calibrated, this file is the calibration.

## Notes

- Per-constraint histograms cannot give the exact joint attainment. `both_lower`/`both_upper` are the Frechet bounds; the truth is between them.
