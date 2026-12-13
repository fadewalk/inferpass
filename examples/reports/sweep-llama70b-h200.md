# inferpass sweep

> Sorted by cost per 1M output tokens. Estimates only.

| precision | TP | max conc. | goodput (req/s) | output tok/s | TTFT p95-ish | TPOT | $/1M out | bottleneck |
|---|---|---|---|---|---|---|---|---|
| fp8 | 8 | 283 | 79.70 | 40,809 | 265 ms | 6.4 ms | $0.23 | kv_memory |
| fp8 | 4 | 263 | 38.73 | 19,831 | 498 ms | 12.3 ms | $0.24 | kv_memory |
| fp8 | 2 | 223 | 18.08 | 9,256 | 870 ms | 22.4 ms | $0.25 | kv_memory |
| fp8 | 1 | 137 | 7.09 | 3,631 | 1197 ms | 35.4 ms | $0.32 | ttft_slo |
| bf16 | 8 | 131 | 27.66 | 14,162 | 290 ms | 8.7 ms | $0.66 | kv_memory |
| bf16 | 4 | 111 | 12.54 | 6,422 | 516 ms | 16.3 ms | $0.73 | kv_memory |
| bf16 | 2 | 71 | 4.67 | 2,390 | 780 ms | 28.2 ms | $0.98 | kv_memory |

The cheapest row is not automatically the right one: check that it still meets the SLO at your target QPS with headroom for burst.
