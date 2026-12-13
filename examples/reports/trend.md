# inferpass trend — CREEP

- baseline: `qwen3-h100`
- runs: 6 (2026-09-01T09:00:00+00:00 → 2026-11-15T09:00:00+00:00)
- rule: 3+ consecutive steps in the same direction, totalling more than 10% for latency/cost and 5% for throughput

| metric | first | latest | cumulative | steps | run total | verdict |
|---|---|---|---|---|---|---|
| TTFT p95 (ms) | 402.00 | 466.00 | +15.9% | 5 | +15.9% | CREEP |
| TPOT p95 (ms) | 31.80 | 33.80 | +6.3% | 5 | +6.3% | STABLE |
| Output throughput (tok/s) | 8,200.00 | 8,200.00 | +0.0% | 0 | +0.0% | STABLE |
| $/1M output tokens | 0.12 | 0.14 | +15.9% | 5 | +15.9% | CREEP |

## Why this is a fail

No single step crossed the gate threshold, which is exactly why it went unnoticed. The direction is consistent and the total is past the budget: this is drift, not noise.

## Suggested action

1. Compare the earliest and latest runs directly with `inferpass gate`.
2. Bisect across the release list rather than inside one release: engine version, precision, scheduler flags, driver, node generation.
3. If the drift is accepted, raise the SLO budget explicitly instead of letting the baseline drift into it.

> Insufficient means fewer than 3 usable runs for that metric, not that it is healthy.

