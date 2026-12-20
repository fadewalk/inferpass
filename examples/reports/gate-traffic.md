# inferpass gate — WARN

- baseline: `examples/bench-vllm-real.json` (vllm)
- candidate: `examples/bench-vllm-real.json` (vllm)
- readback: not provided (the verdict is about the benchmark files as given)
- traffic: `examples/metrics-traffic.txt` — 1/2 shapes matched — output: benchmark 1,024 vs production p50 372 (2.75×)
- exit code: `0`

| metric | baseline | candidate | delta | threshold | 95% CI | verdict |
|---|---|---|---|---|---|---|
| TTFT p95 (ms) | 12,547.48 | 12,547.48 | +0.0% | 10% | - | OK |
| TPOT p95 (ms) | 62.85 | 62.85 | +0.0% | 10% | - | OK |
| Output throughput (tok/s) | 15,828.30 | 15,828.30 | +0.0% | 5% | - | OK |
| Request throughput (req/s) | 15.46 | 15.46 | +0.0% | 5% | - | OK |
| Request goodput (req/s, SLO-bound) | 11.20 | 11.20 | +0.0% | 5% | - | OK |

## Why

- traffic shape: benchmark outputs average 1,024 tokens vs production p50 372 (2.8× longer) — decode time scales with output length, so production TPOT is tested at a different generation length
- parse note (both files): ttft: p95 interpolated between the reported neighbours
- parse note (both files): tpot: p95 interpolated between the reported neighbours

> CI is a bootstrap interval over raw per-request samples when the benchmark provides them; otherwise the verdict is a point estimate and should be treated as weaker evidence.
