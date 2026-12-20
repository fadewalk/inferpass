# Configuration reference

Every field in a `inferpass` plan file, with type, default, unit and what to do
when the default is wrong. Only `model.name` and `hardware.name` are strictly
required when the names exist in the built-in catalog.

```yaml
model:
  name: Qwen3-32B
  dtype: fp8
hardware:
  name: H100-SXM-80GB
  count: 1
  tp: 1
  hourly_usd: 3.00
slo:
  ttft_ms: 800
  tpot_ms: 50
workload:
  prompt_tokens: 1024
  output_tokens: 512
  target_qps: 2
options:
  gpu_mem_util: 0.90
  decode_efficiency: 0.72
```

## `model`

| field | type | default | unit | notes |
|---|---|---|---|---|
| `name` | string | required | - | Catalog name, case-insensitive. Unknown names require the structural fields below. |
| `params_b` | float | from catalog | billions | Total parameters. For MoE this is the full count, including inactive experts. |
| `active_params_b` | float | from catalog | billions | Active parameters per token. Only affects compute (TTFT), not weight bytes. Set it for MoE or the prefill estimate will be far too pessimistic. |
| `layers` | int | from catalog | count | Transformer layers. |
| `hidden` | int | 4096 | count | Hidden size. Currently informational only. |
| `kv_heads` | int | from catalog | count | KV attention heads. With GQA this is much smaller than the query head count; using the wrong value is the most common source of a bad KV estimate. |
| `head_dim` | int | 128 | count | Per-head dimension (usually 64, 128 or 256). |
| `dtype` | string | `bf16` | - | `bf16`, `fp16`, `fp8`, `int8`, `int4`, `awq`, `gptq`, `nvfp4`. Determines both weight bytes and KV bytes. |
| `experts` | int | none | count | MoE expert count. Reporting only. |

KV bytes per token is `2 × layers × kv_heads × head_dim × dtype_bytes`. This is
the number that decides how many sequences fit, so verify it against the real
model config before trusting a capacity plan.

## `hardware`

| field | type | default | unit | notes |
|---|---|---|---|---|
| `name` | string | required | - | Catalog name or alias (`H100`, `a100-80g`, ...). |
| `count` | int | 1 | GPUs | Total GPUs in the deployment. Used for hourly cost. |
| `tp` | int | 1 | GPUs | Tensor parallel degree, must be ≤ `count`. Weights and KV are divided by `tp`; bandwidth is not, which is why TP improves TPOT. |
| `vram_gb` | float | from catalog | GiB | Override for non-catalog cards. |
| `bw_gbps` | float | from catalog | GB/s | HBM bandwidth. Override for MIG slices or unusual SKUs. |
| `tflops_bf16` | float | from catalog | TFLOP/s | Dense BF16. Used only for TTFT. |
| `hourly_usd` | float | from catalog | USD/hour | **Override this.** Catalog prices are public on-demand references, not your contract. |

Built-in GPUs: `H100-SXM-80GB`, `H100-PCIe-80GB`, `H200-SXM-141GB`,
`B200-SXM-192GB`, `A100-SXM-80GB`, `A100-PCIe-80GB`, `L40S-48GB`, `L4-24GB`,
`RTX4090-24GB`, `MI300X-192GB`. Run `inferpass catalog gpus` for the current list.

Built-in models: `Qwen3-32B/14B/8B/4B`, `Qwen3-235B-A22B`, `Llama-3.1-8B/70B`,
`Llama-3.3-70B`, `Mistral-7B`, `GPT-OSS-20B/120B`. Run
`inferpass catalog models`.

If `hourly_usd` is omitted and the GPU is not in the catalog, the command fails:
a cost number with an assumed price is worse than no cost number.

## `slo`

| field | type | default | unit | notes |
|---|---|---|---|---|
| `ttft_ms` | float | 1000 | ms | Time to first token objective, measured at the client. |
| `tpot_ms` | float | 50 | ms | Time per output token. For streaming chat, 40–60 ms feels conversational; batch and agent workloads can tolerate far more. |
| `attainment` | float | 0.99 | ratio | Documented intent only. The estimator uses the point objective; the gate applies it per request. |

The binding constraint is whichever of `ttft_ms` / `tpot_ms` runs out first as
concurrency grows. The report names it explicitly.

## `workload`

| field | type | default | unit | notes |
|---|---|---|---|---|
| `prompt_tokens` | int | 1024 | tokens | Input length. Drives TTFT and the KV footprint. |
| `output_tokens` | int | 512 | tokens | Output length. Together with TPOT it dominates end-to-end latency. |
| `target_qps` | float | none | req/s | If set, the report adds `headroom_vs_target`. Omit it when you only want a ceiling. |

Use the p50 of your real traffic, not the maximum. A capacity plan built on the
longest prompt you have ever seen will recommend hardware you do not need.

## `prefix_cache`

Optional. Declare it when most of each prompt is a shared prefix (a system
prompt, tool schemas, a retrieved document). Omit it and prompts are costed at
full length.

```yaml
prefix_cache:
  hit_rate: 0.85            # required, in [0, 1)
  working_set_tokens: 120000  # optional, >= 1
```

| field | type | default | unit | notes |
|---|---|---|---|---|
| `hit_rate` | float | required | ratio | Share of prompt tokens served from cache. Must be `< 1`: something still has to be prefilled. |
| `working_set_tokens` | int | none | tokens | Distinct prefix tokens the traffic draws on. Compared with the KV pool at `kv_watermark`. |

What changes when it is set:

- **Prefill (TTFT):** MLP FLOPs scale with `prompt × (1 − hit_rate)`;
  attention scales with `prompt × uncached_prompt`, because the uncached suffix
  still attends over the whole context (the cached KV is read, not recomputed).
- **Memory:** the shared working set is counted once, then each in-flight
  sequence only pays for `uncached_prompt + output_tokens`:
  `max_seqs_by_memory = (pool_tokens − working_set_tokens) / (uncached + output)`.
- **Decode (TPOT):** unchanged. Every sequence still reads its whole context
  KV per step.

The cliff. If `working_set_tokens` is greater than the KV pool
(`tokens that fit in KV × kv_watermark`), the shared prefixes cannot all stay
resident; hit rate does not decay smoothly, it collapses (AWS measured 99.4% →
24.9% → 0%). The plan therefore falls back to `hit_rate = 0`, keeps the cold
prefill numbers, and adds a `prefix cache cliff` note. `fits` in the JSON output
is `false`.

If `working_set_tokens` is omitted, the declared hit rate is used as given and
the report notes that whether the KV pool can hold the prefixes was not checked
(`fits` is `null`).

See F15 in [REFERENCES.md](REFERENCES.md) and
`examples/qwen3-32b-h100-prefix-cache.yaml` / `examples/reports/plan-prefix-cache.md`.

## `options`

| field | type | default | unit | notes |
|---|---|---|---|---|
| `gpu_mem_util` | float | 0.90 | ratio | Mirrors vLLM's `--gpu-memory-utilization`. Available memory is `VRAM × util − weights − overhead`. |
| `overhead_gb` | float | 2.0 | GiB | Activations, CUDA context, allocator slack per GPU. |
| `kv_watermark` | float | 0.95 | ratio | Fraction of the KV pool you are willing to fill. Running to 100% causes preemption instead of throughput. |
| `max_num_seqs` | int | 256 | count | Mirrors vLLM's `--max-num-seqs`. If it becomes the binding constraint, the report says so; raise it and re-check TPOT. |
| `decode_efficiency` | float | 0.72 | ratio | Share of HBM bandwidth actually achieved during decode. **Calibrate this first.** |
| `prefill_efficiency` | float | 0.45 | ratio | Share of dense FLOPS achieved during prefill. **Calibrate this second.** |
| `queue_factor` | float | 0.15 | ratio | Empirical TTFT growth per 8 in-flight requests. **Calibrate this third**, from TTFT at concurrency 1, 8 and 32. |

The three efficiency factors are the only knobs that turn an estimate into
something you can defend. Everything else is arithmetic.

## Calibration procedure

1. Deploy the exact configuration you intend to ship.
2. Run the same workload at concurrency 1, 8 and 32 with `vllm bench serve`.
3. Set `prefill_efficiency` so predicted TTFT at c=1 matches measured.
4. Set `decode_efficiency` so predicted TPOT at c=8 matches measured.
5. Set `queue_factor` so predicted TTFT growth from c=8 to c=32 matches.
6. Re-run `inferpass plan` and compare against the measured rows.

If the fit is bad after this, the model is missing an effect (see
[DESIGN.md](DESIGN.md#10-known-error-sources)) rather than mis-tuned.

## Environment

| variable | default | notes |
|---|---|---|
| `INFERPASS_DB` | `.inferpass/baselines.db` | Baseline store location. Set it to a mounted volume in CI if you want history to survive between runs. |

## Exit codes

| code | meaning |
|---|---|
| `0` | command succeeded; for `gate`, PASS or WARN |
| `1` | `gate` verdict is FAIL |
| `2` | configuration or input error (bad YAML, missing field, file not found) |

## Common errors

| message | cause |
|---|---|
| `missing required field model.params_b` | unknown model name and no structural fields supplied |
| `does not fit on <gpu> with tp=N` | weights plus overhead exceed available VRAM; raise `tp` or use fewer bits |
| `hardware.hourly_usd is required` | non-catalog GPU without a price |
| `unknown dtype` | typo in `model.dtype` |
| `hardware.tp=8 exceeds hardware.count=1` | TP shards need distinct GPUs |
| `prefix_cache.hit_rate must be in [0, 1)` | hit rate is 1 (nothing left to prefill) or negative |
| `prefix_cache.working_set_tokens must be >= 1 when set` | zero or negative working set |
| `no comparable metrics found` | the benchmark JSON does not contain TTFT/TPOT/throughput keys |
| `parse note (...): matched by name` | the file matched none of the known layouts; values were matched by field name and may come from the wrong field |
| `parse note (...): p95 interpolated` | the source reported neighbouring percentiles but not p95 itself; the value is interpolated, not measured |
| `parse note (...): no p95` | the source stops below p95; no value is reported rather than extrapolated |
| `parse note (...): unit ... not recognized` | the declared unit is not in the known set, so the value was dropped instead of assumed to be ms |
| `layouts differ (vllm vs aiperf)` | the two sides were measured by different tools; the verdict is capped at WARN |
| `readback mismatch: ...` | a declared server field is not what `observed` reports; the verdict is capped at WARN |
| `readback could not confirm ...` | `observed` has no such field, so the declared value cannot be confirmed |
| `readback file not found` / `is not valid JSON` | `--readback` path is wrong or the file is malformed |
| `traffic snapshot not found` | `--traffic` path is wrong |

### Benchmark layouts

`gate`, `baseline save` and `observe --expect` accept JSON from
`vllm bench serve --save-result`, AIPerf's `profile_export_aiperf.json` and
GuideLLM's `benchmarks.json`. The layout is detected from the file, not from the
file name; `examples/bench-vllm-real.json`, `bench-aiperf.json` and
`bench-guidellm.json` show one of each. `inferpass gate` prints the layout it
detected next to each file, so a surprising number can be traced to how it was
read. GuideLLM's throughput fields are window-level rates, not per-request
rates (F14 explains why). See F14 in [REFERENCES.md](REFERENCES.md) for the
field and unit table.

### Readback file (`gate --readback`)

A small JSON captured from the server the candidate benchmark ran against. It
says what the change declared (`declared`) next to what the server reported
(`observed`); the gate requires every declared key to be confirmed.

```json
{
  "declared": {
    "engine": "vllm",
    "engine_version": "0.31.0",
    "model": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
    "max_model_len": 32768,
    "kv_cache_dtype": "fp8"
  },
  "observed": {
    "engine": "vllm",
    "engine_version": "v0.31.0",
    "model": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
    "max_model_len": 32768,
    "kv_cache_dtype": "auto"
  }
}
```

| part | type | required | notes |
|---|---|---|---|
| `declared` | object (non-empty) | yes | The fields this change claims to be testing. Only scalar values are accepted. |
| `observed` | object (non-empty) | yes | What the server reported back. Extra fields are fine and ignored; only `declared` keys are checked. |

Each `declared` key becomes one check:

| status | meaning | effect |
|---|---|---|
| `matched` | `observed` has the same value | row ok |
| `mismatched` | `observed` has a different value | caps PASS at WARN, reason names the field |
| `unobserved` | `observed` has no such key (or it is null) | caps PASS at WARN, reason names the field |

Comparison forgives spelling, not values: numbers compare numerically
(`32768 == 32768.0`); strings ignore case and surrounding whitespace; `model`
drops the org prefix (`Qwen/Qwen3-32B` equals `Qwen3-32B`); `engine_version`
drops a leading `v`. A mapping or list inside `declared` / `observed` is an
input error (exit 2), not a guess.

One extra check is added automatically: when the candidate benchmark file names
a `model` and `observed` has a `model`, the two must agree — a readback captured
from a different server is caught. When the benchmark file has no model (some
AIPerf exports), the check is skipped.

A readback problem never produces FAIL and never changes the exit code: a wrong
claim is not a regression, it is evidence that the verdict is about another
configuration. The gate report always prints a `readback:` line — `not
provided` when the flag was not used. The JSON output carries the same under
`"readback"` (`null` when not provided).

### Traffic shape (`gate --traffic`)

`gate --traffic SNAPSHOT` checks whether the candidate benchmark was shaped
like production. `SNAPSHOT` is a Prometheus text `/metrics` capture from the
serving deployment (the same file `observe` reads). Only two histograms are
used:

| histogram | read as |
|---|---|
| `vllm:request_prompt_tokens` | production prompt tokens: p50 and p95 via `histogram_quantile` interpolation |
| `vllm:request_generation_tokens` | production output tokens: p50 and p95 |

The benchmark side is the mean prompt and output length over completed
requests: `total_input / completed` and `total_output / completed` from
`vllm bench serve --save-result`. Tools that do not report per-request token
counts (GuideLLM, AIPerf) leave the shape unmeasured for now.

Each dimension is `matched` when the benchmark mean lies within a factor of 2
of the production p50 (`[0.5×, 2×]`); otherwise `shorter` or `longer`.

| status | meaning | effect |
|---|---|---|
| `matched` | benchmark mean within 2× of production p50 | ok |
| `shorter` / `longer` | benchmark mean below 0.5× or above 2× production p50 | caps PASS at WARN; the reason names the dimension and the ratio |
| `unmeasured` | benchmark has no token counts, or the snapshot has no histogram | caps PASS at WARN; the reason says which side is missing |

A mismatch never fails a release: the benchmark is not wrong, it is answering
about a different workload. Like `--readback`, the check only lowers PASS to
WARN and never changes the exit code. The p95 is carried in the JSON beside
p50 for context but is not gated.

If the snapshot has several series for a histogram (more than one
`model_name`), buckets are summed and the JSON notes say so — take the snapshot
from a single model for an exact comparison.

See `examples/metrics-traffic.txt` and `examples/reports/gate-traffic.md`
(benchmark prompt 1,024 vs production p50 1,621: matched; benchmark output
1,024 vs production p50 372: 2.75× longer → WARN).
