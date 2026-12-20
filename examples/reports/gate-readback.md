# inferpass gate — WARN

- baseline: `examples/bench-vllm-real.json` (vllm)
- candidate: `examples/bench-vllm-real.json` (vllm)
- readback: `examples/readback-mismatch.json` — 5/7 fields matched — kv_cache_dtype: declared 'fp8' / observed 'auto'; prefix_caching: not observed
- traffic: not provided (the verdict is about the benchmark's own workload)
- exit code: `0`

| metric | baseline | candidate | delta | threshold | 95% CI | verdict |
|---|---|---|---|---|---|---|
| TTFT p95 (ms) | 12,547.48 | 12,547.48 | +0.0% | 10% | - | OK |
| TPOT p95 (ms) | 62.85 | 62.85 | +0.0% | 10% | - | OK |
| Output throughput (tok/s) | 15,828.30 | 15,828.30 | +0.0% | 5% | - | OK |
| Request throughput (req/s) | 15.46 | 15.46 | +0.0% | 5% | - | OK |
| Request goodput (req/s, SLO-bound) | 11.20 | 11.20 | +0.0% | 5% | - | OK |

## Why

- readback mismatch: kv_cache_dtype declared 'fp8', server reported 'auto' — this run is not testing what was declared
- readback could not confirm prefix_caching: not reported by the server
- parse note (both files): ttft: p95 interpolated between the reported neighbours
- parse note (both files): tpot: p95 interpolated between the reported neighbours

> CI is a bootstrap interval over raw per-request samples when the benchmark provides them; otherwise the verdict is a point estimate and should be treated as weaker evidence.
