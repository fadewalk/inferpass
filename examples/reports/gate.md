# inferpass gate — FAIL

- baseline: `examples/bench-vllm-real.json` (vllm)
- candidate: `examples/bench-vllm-candidate.json` (vllm)
- readback: not provided (the verdict is about the benchmark files as given)
- traffic: not provided (the verdict is about the benchmark's own workload)
- exit code: `1`

| metric | baseline | candidate | delta | threshold | 95% CI | verdict |
|---|---|---|---|---|---|---|
| TTFT p95 (ms) | 12,547.48 | 14,429.61 | +15.0% | 10% | - | WARN |
| TPOT p95 (ms) | 62.85 | 62.85 | +0.0% | 10% | - | OK |
| Output throughput (tok/s) | 15,828.30 | 15,828.30 | +0.0% | 5% | - | OK |
| Request throughput (req/s) | 15.46 | 15.46 | +0.0% | 5% | - | OK |
| Request goodput (req/s, SLO-bound) | 11.20 | 9.10 | -18.7% | 5% | - | FAIL |

## Why

- TTFT p95 (ms): +15.0% vs baseline, outside threshold but not conclusive
- Request goodput (req/s, SLO-bound): -18.7% vs baseline (threshold 5%)
- parse note (both files): ttft: p95 interpolated between the reported neighbours
- parse note (both files): tpot: p95 interpolated between the reported neighbours

## Suggested action

1. Re-run both sides once to rule out machine noise (same node, same power state).
2. If the regression reproduces, bisect the change: engine version → precision → scheduler flags → driver.
3. Block the rollout until the delta is back inside the threshold, or record an explicit, time-boxed exception.

> CI is a bootstrap interval over raw per-request samples when the benchmark provides them; otherwise the verdict is a point estimate and should be treated as weaker evidence.
