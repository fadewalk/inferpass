# inferpass plan — Qwen3-32B on H100-SXM-80GB

> Estimate only. Source: `examples/qwen3-32b-h100-prefix-cache.yaml`. Calibrate efficiency factors against a measured run before using these numbers for procurement.

## Verdict

| item | value |
|---|---|
| fits on hardware | yes |
| precision | fp8 |
| tensor parallel | TP=1 |
| max concurrency within SLO | 79 (SLO: TTFT ≤ 800 ms, TPOT ≤ 50 ms) |
| goodput | 3.06 req/s · 1,568 output tok/s |
| cost | $0.53 / 1M output tokens · $0.03 / 1M total tokens |
| cost basis | 1 GPU(s) billed at $3.00/GPU/h (cost_basis=tp) |
| bottleneck | tpot_slo |
| headroom vs target | +53% |

## Memory (per GPU shard)

| item | value |
|---|---|
| weights | 30.5 GiB |
| KV pool available | 39.5 GiB |
| KV bytes per token | 131,072 |
| tokens that fit in KV | 323,195 |
| sequences that fit in KV | 107 (at 1,229 uncached + 512 output tokens/seq, after 120,000 working-set tokens, watermark 95%) |

## Prefix cache

| item | value |
|---|---|
| declared hit rate | 85% |
| effective hit rate | 85% |
| working set | 120,000 tokens |
| KV pool at watermark | 307,035 tokens |
| working set fits in KV pool | yes |

## Latency

| metric | at max concurrency | SLO | headroom |
|---|---|---|---|
| TTFT | 259 ms | 800 ms | +541 ms |
| TPOT | 49.9 ms | 50 ms | +0.1 ms |
| end-to-end | 25791 ms | - | - |
| prefill only (c=1) | 105 ms | - | - |

## Workload

| item | value |
|---|---|
| prompt tokens | 8,192 |
| output tokens | 512 |
| target QPS | 2.0 |
| hourly cost | $3.00 |

## Notes

- attention is 14% of prefill FLOPs at 8,192 prompt tokens; long-context runs are dominated by it, so chunked prefill and prefix caching matter more than TP here.
- Decode bandwidth is the binding constraint: the next request would push TPOT past SLO. Levers: higher TP, FP8/NVFP4 weights, or a looser TPOT SLO.
- Estimate only. Calibrate decode_efficiency / prefill_efficiency / queue_factor against a measured run before using these numbers for procurement.

## Next step

Run a real benchmark and let `gate` narrow the error bar:

```bash
vllm bench serve --model <model> --save-result --result-filename cand.json
inferpass baseline save --name Qwen3-32B-H100-SXM-80GB --file cand.json
inferpass gate --baseline cand.json --candidate next.json
```
