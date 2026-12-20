# inferpass gate — WARN

- baseline: `examples/bench-baseline.json` (vllm)
- candidate: `examples/bench-candidate-warn.json` (vllm)
- readback: not provided (the verdict is about the benchmark files as given)
- traffic: not provided (the verdict is about the benchmark's own workload)
- exit code: `0`

| metric | baseline | candidate | delta | threshold | 95% CI | verdict |
|---|---|---|---|---|---|---|
| TTFT p95 (ms) | 402.00 | 455.00 | +13.2% | 10% | [-0.1, +30.7] | WARN |
| TPOT p95 (ms) | 31.80 | 33.00 | +3.8% | 10% | [-10.5, +13.8] | OK |
| Output throughput (tok/s) | 8,207.00 | 7,950.00 | -3.1% | 5% | - | OK |
| Request throughput (req/s) | 16.03 | 15.50 | -3.3% | 5% | - | OK |

## Why

- TTFT p95 (ms): +13.2% vs baseline, outside threshold but not conclusive

> CI is a bootstrap interval over raw per-request samples when the benchmark provides them; otherwise the verdict is a point estimate and should be treated as weaker evidence.
