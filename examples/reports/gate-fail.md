# inferpass gate — FAIL

- baseline: `examples/bench-baseline.json` (vllm)
- candidate: `examples/bench-candidate-fail.json` (vllm)
- readback: not provided (the verdict is about the benchmark files as given)
- traffic: not provided (the verdict is about the benchmark's own workload)
- exit code: `1`

| metric | baseline | candidate | delta | threshold | 95% CI | verdict |
|---|---|---|---|---|---|---|
| TTFT p95 (ms) | 402.00 | 540.00 | +34.3% | 10% | [+18.0, +55.6] | FAIL |
| TPOT p95 (ms) | 31.80 | 36.50 | +14.8% | 10% | [+0.9, +33.7] | WARN |
| Output throughput (tok/s) | 8,207.00 | 7,180.00 | -12.5% | 5% | - | FAIL |
| Request throughput (req/s) | 16.03 | 14.00 | -12.7% | 5% | - | FAIL |

## Why

- TTFT p95 (ms): +34.3% vs baseline (threshold 10%)
- TPOT p95 (ms): +14.8% vs baseline, outside threshold but not conclusive
- Output throughput (tok/s): -12.5% vs baseline (threshold 5%)
- Request throughput (req/s): -12.7% vs baseline (threshold 5%)

## Suggested action

1. Re-run both sides once to rule out machine noise (same node, same power state).
2. If the regression reproduces, bisect the change: engine version → precision → scheduler flags → driver.
3. Block the rollout until the delta is back inside the threshold, or record an explicit, time-boxed exception.

> CI is a bootstrap interval over raw per-request samples when the benchmark provides them; otherwise the verdict is a point estimate and should be treated as weaker evidence.
