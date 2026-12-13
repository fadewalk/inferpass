# inferpass gate — WARN

- baseline: `examples/bench-baseline.json`
- candidate: `examples/bench-candidate-warn.json`
- exit code: `0`

| metric | baseline | candidate | delta | threshold | 95% CI | verdict |
|---|---|---|---|---|---|---|
| TTFT p95 (ms) | 402.00 | 455.00 | +13.2% | 10% | [-9.0, +46.6] | WARN |
| TPOT p95 (ms) | 31.80 | 33.00 | +3.8% | 10% | [-34.4, +14.7] | OK |
| Output throughput (tok/s) | 8,207.00 | 7,950.00 | -3.1% | 5% | - | OK |
| Request throughput (req/s) | 16.03 | 15.50 | -3.3% | 5% | - | OK |

## Why

- TTFT p95 (ms): +13.2% vs baseline, outside threshold but not conclusive

> CI is a bootstrap interval over raw per-request samples when the benchmark provides them; otherwise the verdict is a point estimate and should be treated as weaker evidence.
