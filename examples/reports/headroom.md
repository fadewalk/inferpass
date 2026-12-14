# inferpass headroom — TIGHT

- plan: `examples/qwen3-32b-h100.yaml`
- metrics: `examples/metrics-snapshot.txt`
- SLO: TTFT <= 800 ms, TPOT <= 50 ms
- binding constraint: kv_memory

## Where the room is

| dimension | capacity | now | headroom |
|---|---|---|---|
| concurrent requests | 199 (plan) | 165 | +14.5% (23.9 slots) |
| KV cache | 95% watermark | 83% | +12.0 points |
| queue | 0 waiting | 0 waiting | - |

## What this means

The remaining concurrency is a small fraction of what is running. This is the window where a rollout, a retry storm or a traffic bump turns into an incident: the queue appears before the latency p95 moves.
