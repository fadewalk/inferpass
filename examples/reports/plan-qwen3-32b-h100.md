# inferpass plan — Qwen3-32B on H100-SXM-80GB

> Estimate only. Source: `examples/qwen3-32b-h100.yaml`. Calibrate efficiency factors against a measured run before using these numbers for procurement.

## Verdict

| item | value |
|---|---|
| fits on hardware | yes |
| precision | fp8 |
| tensor parallel | TP=1 |
| max concurrency within SLO | 199 (SLO: TTFT ≤ 800 ms, TPOT ≤ 50 ms) |
| goodput | 13.81 req/s · 7,070 output tok/s |
| cost | $0.12 / 1M output tokens · $0.04 / 1M total tokens |
| cost basis | 1 GPU(s) billed at $3.00/GPU/h (cost_basis=tp) |
| bottleneck | kv_memory |
| headroom vs target | +590% |

## Memory (per GPU shard)

| item | value |
|---|---|
| weights | 30.5 GiB |
| KV pool available | 39.5 GiB |
| KV bytes per token | 131,072 |
| tokens that fit in KV | 323,195 |
| sequences that fit in KV | 199 (at 1536 tokens/seq, watermark 95%) |

## Latency

| metric | at max concurrency | SLO | headroom |
|---|---|---|---|
| TTFT | 363 ms | 800 ms | +437 ms |
| TPOT | 27.4 ms | 50 ms | +22.6 ms |
| end-to-end | 14412 ms | - | - |
| prefill only (c=1) | 77 ms | - | - |

## Workload

| item | value |
|---|---|
| prompt tokens | 1,024 |
| output tokens | 512 |
| target QPS | 2.0 |
| hourly cost | $3.00 |

## Notes

- KV cache / VRAM is the binding constraint. More concurrency needs a smaller KV footprint (FP8 KV, shorter context, GQA) or more GPUs.
- Estimate only. Calibrate decode_efficiency / prefill_efficiency / queue_factor against a measured run before using these numbers for procurement.

## Next step

Run a real benchmark and let `gate` narrow the error bar:

```bash
vllm bench serve --model <model> --save-result --result-filename cand.json
inferpass baseline save --name Qwen3-32B-H100-SXM-80GB --file cand.json
inferpass gate --baseline cand.json --candidate next.json
```
