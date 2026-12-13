# inferpass sweep

> Sorted by cost per 1M output tokens. Estimates only.

| precision | TP | max conc. | goodput (req/s) | output tok/s | TTFT p95-ish | TPOT | $/1M out | bottleneck |
|---|---|---|---|---|---|---|---|---|
| fp8 | 8 | 283 | 74.54 | 38,167 | 511 ms | 6.4 ms | $0.24 | kv_memory |
| fp8 | 4 | 263 | 36.26 | 18,567 | 960 ms | 12.3 ms | $0.50 | kv_memory |
| bf16 | 8 | 131 | 27.72 | 14,194 | 279 ms | 8.7 ms | $0.66 | kv_memory |
| fp8 | 2 | 144 | 13.78 | 7,054 | 1196 ms | 18.1 ms | $1.32 | ttft_slo |
| bf16 | 4 | 111 | 12.57 | 6,436 | 497 ms | 16.3 ms | $1.45 | kv_memory |
| bf16 | 2 | 71 | 4.68 | 2,395 | 751 ms | 28.2 ms | $3.90 | kv_memory |
| fp8 | 1 | 46 | 3.23 | 1,655 | 1198 ms | 25.5 ms | $5.64 | ttft_slo |

The cheapest row is not automatically the right one: check that it still meets the SLO at your target QPS with headroom for burst.
