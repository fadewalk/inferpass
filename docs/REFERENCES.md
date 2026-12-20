# References: where every number comes from

Every formula and constant in the estimator is listed here with its source, the
approximation it makes, and the conditions under which it stops being true.

If a number in the code is not traceable to this document, that is a bug. Add
the entry before the code, not after.

## 1. Terms

| Term | Definition used here | Source |
|---|---|---|
| **TTFT** | Time from request arrival to the first output token, including queueing and prefill | [NVIDIA AIPerf docs](https://docs.nvidia.com/aiperf/v0.13.0/getting-started/ai-perf-comprehensive-llm-benchmarking), [Edinburgh course notes](https://opencourse.inf.ed.ac.uk/sites/default/files/2026-10/model_inference_systems.pdf) |
| **TPOT** | Time per output token, averaged over one request; the same quantity as ITL/TBT when no speculation is used | same |
| **Goodput** | Requests per second that meet **every** SLO constraint. Not throughput | [AIPerf](https://docs.nvidia.com/aiperf/v0.13.0/getting-started/ai-perf-comprehensive-llm-benchmarking) (cites DistServe), [IETF draft: Inference_Goodput](https://www.ietf.org/archive/id/draft-calabria-bmwg-ai-fabric-terminology-02.html) |
| **SLO / attainment** | The latency budget a request must satisfy, and the fraction of requests that must satisfy it | standard SRE usage |

Why this matters: a system at saturation can hold raw throughput near peak while
goodput collapses toward zero, because queued requests miss TTFT. Throughput
tells you what the machine did; goodput tells you what the user got. This is the
single most important distinction in the tool, and the reason `infeasible_slo`
reports goodput 0 instead of "throughput at concurrency 1".

## 2. Formulas

Notation: `P` total parameters, `P_a` active parameters (MoE), `L` layers,
`H` hidden size, `H_kv` KV heads, `D` head dim, `b` bytes per element,
`c` concurrency, `n` prompt tokens, `o` output tokens, `TP` tensor parallel
degree, `BW` HBM bandwidth, `F` dense peak FLOPS.

### F1 — Weight memory

```
weights_bytes = P × 1e9 × b
weights_per_gpu = weights_bytes / TP
```

Approximation: parameters are counted as 10^9 each; embeddings and the LM head
are assumed to shard like everything else. Real engines often replicate the
embedding table, so this is mildly optimistic for small TP on large vocabularies.

### F2 — KV cache per token

```
kv_bytes_per_token = 2 × L × H_kv × D × b
```

Source: vLLM, verbatim in both places —

- [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm):
  `2 (key/value) * block_size * num_kv_heads * head_size * dtype_num_bytes`
- [vLLM KV cache interface](https://docs.vllm.ai/en/v0.9.1/api/vllm/v1/kv_cache_interface.html):
  `page_size_bytes = coef * block_size * num_kv_heads * head_size * dtype_size`,
  where `coef = 1` for MLA and `2` otherwise
- [vLLM-Omni memory guide](https://docs.vllm.ai/projects/vllm-omni/en/stable/configuration/gpu_memory_utilization/):
  `batch × seq × hidden × layers × 2 × dtype_size` (the MHA form, where
  `H = H_kv × D`)

**Not valid for MLA.** DeepSeek-style latent attention stores one compressed
latent vector per token instead of a K and a V per head — roughly an order of
magnitude smaller. The catalog marks such models `use_mla: true` and validation
refuses them rather than emitting a wrong number.

**Not valid for hybrid/sliding-window models** (gpt-oss, Gemma 2/3, Jamba).
Those reserve KV only for the last `sliding_window` tokens on some layers; our
number is then an upper bound.

### F3 — Usable memory per GPU

```
usable = VRAM × gpu_mem_util − weights_per_gpu − overhead_gb
```

Source for the shape: vLLM's `gpu_memory_utilization` accounting
([vLLM-Omni guide](https://docs.vllm.ai/projects/vllm-omni/en/stable/configuration/gpu_memory_utilization/)):
a budget of `total × utilization`, from which weights, activations, CUDA graphs
and runtime overhead are subtracted before the KV cache gets the rest.

We collapse activations + CUDA graphs + non-torch allocations into one
`overhead_gb` (default 2 GiB). For long-context or large-batch serving this
underestimates overhead; raise it, or calibrate against a startup log that prints
the real KV pool size.

### F4 — Sequences that fit in KV

```
max_seqs_by_memory = (usable / kv_bytes_per_token) × kv_watermark / (n + o)
```

Peak-footprint accounting: every in-flight sequence is assumed to hold its full
prompt **and** full output simultaneously. This is conservative — a request that
just started holds almost nothing — but it matches what a paged allocator must be
able to guarantee at the worst moment. `kv_watermark` (0.95) leaves room for the
allocator's block fragmentation.

### F5 — TTFT (prefill, compute bound)

```
mlp_flops       = 2 × P_a × 1e9 × n
attention_flops = 4 × L × n² × H
ttft_base       = (mlp_flops + attention_flops) / (F × TP × η_prefill)
ttft(c)         = ttft_base × (1 + queue_factor × (c − 1) / 8)
```

The `2 × P` term is the standard forward-pass count (2 FLOPs per parameter per
token), see the roofline framing in [Williams, Waterman & Patterson, CACM 2009](https://cacm.acm.org/research/roofline-an-insightful-visual-performance-model-for-multicore-architectures/)
for why a compute roof is the right bound in this regime.

The attention term is the per-layer cost of `Q·Kᵀ` and `scores·V`:
`2 × (2 × n² × D) × H_heads`, which reduces to `4 × L × n² × H`. It is ~2% of
prefill at 1k tokens and ~15% at 8k, which is exactly why long-context planning
feels worse than linear.

**`F` is the dense peak for the dtype in use.** Hopper and Blackwell have a
separate FP8 pipe at 2× the BF16 rate; Ampere and consumer Ada do not, and there
the code uses the BF16 rate and says so in the notes. Using sparse (2×) numbers
would double-count.

**The queue term is empirical, not physical.** `queue_factor` (default 0.15,
meaning "each 8 in-flight requests adds 15% of base prefill time") is a
calibration knob, not a queueing model. A real M/G/1 or processor-sharing model
would be better; see the Fleet Sim entry in [LANDSCAPE.md](LANDSCAPE.md) for a
tool that simulates queues properly.

### F6 — TPOT (decode, bandwidth bound)

```
tpot(c) = (weights_per_gpu + c × kv_bytes_per_token × (n + o/2) / TP) / (BW × η_decode)
```

Each decode step re-reads all weights plus the KV cache of every in-flight
sequence, and is bounded by HBM bandwidth. This is the standard roofline
argument for decode and matches the multi-user roofline form used in
[teaching material on LLM serving](https://es.d2l.ai/slides/pytorch/chapter_appendix-tools-for-deep-learning/model-serving.pdf).

`n + o/2` is the average context held during generation. Note the deliberate
inconsistency with F4: memory is sized for the **peak** footprint (n + o), while
TPOT is computed at the **average** footprint. Being conservative on capacity and
realistic on latency is the right trade; it is not an accident.

### F7 — Goodput

```
e2e(c)      = ttft(c) + tpot(c) × o
goodput     = c / e2e(c)          when c meets every SLO
goodput     = 0                   otherwise
```

Closed-loop assumption: `c` requests are always in flight, so request rate is
`concurrency / latency`. This is Little's law applied to a fixed-concurrency
service — the same assumption a load balancer with a connection cap creates.

By the definition in §1, if no concurrency satisfies the SLO, goodput is zero.
Earlier versions reported the c=1 throughput here; that was a definition error.

### F8 — Unit cost

```
billed_gpus  = TP            (cost_basis: "tp", default)
             = hardware.count (cost_basis: "count")
hourly       = price_per_gpu_hour × billed_gpus
cost_per_1M_output = hourly × 1e6 / (goodput_output_tokens_per_s × 3600)
```

Charging `TP` GPUs is what makes a TP sweep meaningful: a 2-way shard on an
8-GPU node consumes 2 GPU-hours of capacity, not 8. If the node is dedicated and
the other 6 GPUs cannot serve a second replica, set `cost_basis: count` — the
report prints which basis was used.

### F9 — Binding constraint

Each SLO yields a closed-form maximum concurrency (F5 and F6 solved for `c`),
and memory yields F4. The answer is the minimum, and the bottleneck is the name
of the term that produced it. This is why the report can say *why* capacity is
what it is instead of only *what* it is.

### F10 — Quantile from Prometheus buckets

```
rank        = q × total
found       = first bucket whose cumulative count ≥ rank
quantile    = low_le + (high_le − low_le) × (rank − low_count) / (high_count − low_count)
```

This is Prometheus' `histogram_quantile`, including the case that matters:
when `found` is the `+Inf` bucket, the result is the previous bucket's upper
bound. That is a **floor**, not an estimate — every request in the tail could be
arbitrarily slower. `observe` reports it as a number because that is what the
data supports, and the note in the report says so.

Fails when: the bucket layout is coarse near the SLO (a 100 ms gap makes the
interpolation guesswork), or the histogram was recorded with a different
definition than the benchmark (vLLM records TPOT as
`(e2e − TTFT) / (output_tokens − 1)`, and zero for one-token responses;
`vllm bench serve` excludes those, so the two p95 values are not identical by
construction).

### F11 — SLO attainment, and why it is a bound

```
ttft_ratio = ratio_below(ttft_buckets, ttft_slo)
tpot_ratio = ratio_below(tpot_buckets, tpot_slo)
both_lower = max(0, ttft_ratio + tpot_ratio − 1)     Fréchet
both_upper = min(ttft_ratio, tpot_ratio)             Fréchet
```

Two one-dimensional histograms cannot tell you how many requests satisfied both
constraints: the correlation is missing. The report prints the Fréchet bounds and
never a single "goodput %", because a precise-looking number with an unknown
error of up to 100% is worse than an honest interval.

Fails when: the two constraints are strongly correlated (long prompts are slow to
first token *and* slow per token) — then the truth sits near the upper bound. It
also cannot exclude aborted requests from the histogram: vLLM records latency for
every finished request, including ones that ended by length.

### F12 — Observed unit cost

```
tokens      = generation_tokens_total(after) − generation_tokens_total(before)
rate        = tokens / window_s
cost_per_1M = hourly_cost_usd × (window_s / 3600) / tokens × 1e6
```

For a single snapshot, `window_s` is the process uptime and the result is a
**lifetime average** — it includes cold start, warmup and any idle period since
boot. Two snapshots give the interval cost, which is what an incident review
wants. A counter that goes backwards means a restart; the tool then refuses to
compute a rate rather than averaging across the restart.

Fails when: `hourly_cost_usd` comes from the plan (list price), not the bill.
Spot instances, reserved capacity and egress are not in it. This number answers
"is this configuration economical", not "what did finance pay".

### F13 — Live headroom from KV occupancy

```
footprint_per_request = kv_usage × kv_pool / running
slots                 = running × (watermark − kv_usage) / kv_usage
headroom_pct          = slots / running × 100
```

Algebraically the pool size cancels, which is why `headroom` needs only two
gauges: `vllm:kv_cache_usage_perc` and `vllm:num_requests_running`. The estimate
answers "how many more requests of the *current average shape* fit before the
watermark".

Why KV and not GPU utilisation: a decode-bound engine sits near 100% SM
occupancy while still having KV room, so utilisation cannot tell you when the
next request stops fitting. KV (and the waiting queue) move first; p95 moves
last. That ordering is the entire reason this command exists.

Fails when:

- **The request mix changes.** The formula freezes the average footprint. A burst
  of long prompts raises it, and the real slots are fewer than reported. Re-check
  under the new mix rather than trusting an old number.
- **The prefix cache hit rate moves.** `kv_usage` counts blocks held, including
  cached prefixes; a cache flush frees memory without changing demand.
- **More than one replica.** Each engine exposes its own gauges; sum `running`,
  and take the **minimum** headroom across replicas, never the average. Routing
  is not balanced enough for an average to be safe.

### F14 — Benchmark layouts, and why units are read before numbers

The gate compares numbers produced by other tools, so the definition of each
number matters more than the arithmetic on it. The three supported layouts do
not agree on field names, percentile shape, or unit:

| | TTFT | percentiles | unit |
|---|---|---|---|
| vLLM `--save-result` | `mean_ttft_ms`, `median_ttft_ms`, `std_ttft_ms` | `percentiles_ttft_ms`, a list of `(percentile, value)` pairs, scale 0–100 from `--metric-percentiles` | milliseconds, in the field name |
| AIPerf `profile_export_aiperf.json` | `time_to_first_token` block: `avg`, `p50`–`p99` | same block | a `unit` string inside every metric block |
| GuideLLM `benchmarks.json` | `time_to_first_token_ms.total` → `mean` / `p95` / `p99` | inside the distribution summary | milliseconds in the field name, **except `request_latency`, which is seconds** |

Four consequences the parser implements:

1. **A scalar `p95_ttft_ms` does not exist in vLLM's summary.** Percentiles are
   pairs. Reading only flat keys leaves TTFT p95 empty on real files, and an
   empty metric does not fail a gate — it silently removes the check. The parser
   reads the pairs and interpolates p95 from the reported neighbours, labelling
   it. It never extrapolates: with data down to p90 there is no p95, and
   inventing one would understate the tail exactly where the gate looks.

2. **The unit is data, not a convention.** 800 ms and 0.8 s both pass a 1000 ms
   threshold. A value whose unit is neither declared nor in the field name is
   dropped with a note instead of being assumed to be milliseconds.

3. **GuideLLM's `*_per_second` fields are window-level, not per-request.**
   They are built by `rate_distribution_from_timings`, which computes event
   rates over intervals weighted by interval duration, so the mean is throughput
   over the measurement window. Reading them as "rate per request" would understate
   aggregate throughput by roughly the concurrency. The same function is applied
   to `request_goodput`, which the schema documents as computed over the same
   window as `requests_per_second` precisely so the two are comparable.

4. **ITL is not TPOT.** vLLM documents TPOT as
   `(end-to-end latency − TTFT) / (output tokens − 1)` aggregated per request, while
   inter-token latency is the gap between streamed chunks. The two are close
   under standard one-token-per-chunk decoding and diverge under chunking or
   speculative decoding. Substituting one for the other would hide a real
   difference, so a file that reports only ITL produces no TPOT row.

Fails when:

- **The two sides were measured by different tools.** A delta can come from the
  measurement change rather than the code change, so the verdict is capped at
  WARN in that case instead of returning a clean PASS.
- **The engine changed how buckets are emitted.** With `--stream-interval`,
  one streamed chunk carries several tokens; ITL then measures chunk gaps while
  TPOT still normalizes per output token.
- **Preemption is happening.** Swapped or preempted requests make occupancy
  oscillate; the number is still directionally right but noisy.

### F15 — Prefix cache: hit rate, working set, and the cliff

```
uncached        = n × (1 − h_eff)
mlp_flops       = 2 × P_a × 1e9 × uncached
attention_flops = 4 × L × n × uncached × H
pool_tokens     = (usable / kv_bytes_per_token) × kv_watermark
h_eff           = h        if working_set ≤ pool_tokens
                = h        if working_set is not declared (assumed)
                = 0        if working_set > pool_tokens   (cliff)
max_seqs        = (pool_tokens − working_set) / (uncached + o)
```

Source for the shape: AWS's prompt-caching write-up reports the cache as a step
function, not a smooth curve — 99.4% hit rate while the prefix working set fits
the KV pool, 24.9% as soon as one prefix does not fit, 0% beyond, with TTFT back
at the cold-prefill level (~2,097 ms). Because the transition is a cliff, the
estimator does not interpolate at the edge: a working set larger than the pool
is estimated at `h = 0` and the plan says so.

Why the uncached suffix still pays attention against the full `n`: the cached
KV is read, not recomputed. Per layer `Q·Kᵀ` and `scores·V` cost `m × n` with
`m = n(1 − h)`, while QKV projections and the FFN only run for `m` tokens.
Decode (F6) is unchanged — every sequence reads its whole context KV per step.

The memory term counts the shared working set once and only the uncached
suffix plus the output per in-flight sequence:
`working_set + c × (uncached + o) ≤ pool_tokens`. The peak-footprint caveat
from F4 still applies to the per-sequence part.

Assumption: `h` is the expected hit rate of an average request. Real traffic
mixes hits and misses, and an SLO is about the tail; the miss path is the `h = 0`
column of this formula. Treat `hit_rate` as a planning assumption and verify it
against the gate.

### F16 — Workload representativeness

```
bench_prompt_mean = total_input  / completed        (vLLM bench serve JSON)
bench_output_mean = total_output / completed
prod_prompt_p50   = histogram_quantile(0.5,  vllm:request_prompt_tokens)
prod_output_p50   = histogram_quantile(0.5,  vllm:request_generation_tokens)
ratio             = bench_mean / prod_p50
matched  iff  1 / factor ≤ ratio ≤ factor           (factor = 2)
```

Why these histograms: vLLM exposes `vllm:request_prompt_tokens` ("Histogram of
input prompt token counts") and `vllm:request_generation_tokens` ("Histogram of
generation token counts") as request-level metrics, precisely the "characteristics
(size and timing) of individual requests" category. The same `histogram_quantile`
interpolation as F10 applies; bucket bounds are token counts, not seconds.

Why compare the mean against p50: the benchmark reports a total and a count, so
the only shape it can give is the mean; production is summarised by its median
request, which is what the mean approximates when the distribution is not
skewed. The factor of 2 band is a flag, not a test: it catches "the benchmark
ran 1k prompts while production's median is 4k", not a 10% difference. It is
deliberately coarse because the decision it changes is a WARN, never a FAIL.

Why it matters: prefill FLOPs scale linearly with prompt tokens for the MLP and
quadratically for attention (F5), and decode time scales with output length
(F6), so a benchmark whose shape differs from production measures a different
operating point. Replay studies make the same point from the other side: small
changes in how a workload is generated move agent benchmark results by a large
fraction (XPerf), and synthetic prompts without production prefix sharing lose
the cache behaviour production has (GPU Smith trace loss matrix).

Limits: the mean hides the tail. A benchmark that matches the production p50
can still miss a heavy p95; p95 is reported in the JSON for exactly that
reader. Only vLLM benchmark files carry per-request token counts today, so
GuideLLM and AIPerf candidates come out `unmeasured` (WARN, not PASS).

## 3. Hardware constants

All values are **dense** peaks. Vendor pages quote sparse numbers (usually 2×)
in the headline; a serving engine executes dense GEMMs.

| GPU | VRAM | BW (GB/s) | BF16 dense (TFLOPS) | FP8 dense (TFLOPS) | Source |
|---|---|---|---|---|---|
| H100 SXM | 80 GB | 3350 | 989 | 1979 | [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/), [PNY datasheet](https://www.pny.com/File%20Library/Company/Support/Product%20Brochures/NVIDIA%20Data%20Center%20GPUs/english/nvidia-h100-datasheet.pdf) |
| H100 PCIe | 80 GB | 2000 | 756 | 1513 | same |
| H200 SXM | 141 GB | 4800 | 989 | 1979 | NVIDIA datasheet |
| B200 SXM | 192 GB | 8000 | 2250 | 4500 | NVIDIA datasheet |
| A100 SXM | 80 GB | 2039 | 312 | — | NVIDIA datasheet (no FP8 pipe) |
| A100 PCIe | 80 GB | 1935 | 312 | — | same |
| L40S | 48 GB | 864 | 362 | 733 | NVIDIA datasheet |
| L4 | 24 GB | 300 | 121 | 242 | NVIDIA datasheet |
| RTX 4090 | 24 GB | 1008 | 165 | — | consumer Ada, no FP8 pipe |
| MI300X | 192 GB | 5300 | 1300 | 2615 | AMD datasheet |

The H100 row is the one worth checking by hand: NVIDIA's page lists
`BFLOAT16 Tensor Core 1,979` with a footnote for sparsity, so the dense number is
989 — which is what appears here and what makes FP8 1979, not 3958.

Prices are **reference on-demand rates**, not quotes. They are wrong for any
contract with a discount, and they are wrong for reserved capacity. Override
`hardware.hourly_usd`.

## 4. Efficiency factors

`prefill_efficiency` (0.45), `decode_efficiency` (0.72) and `queue_factor`
(0.15) are **calibration parameters**, not physical constants. They absorb:
kernel launch overhead, unfused ops, TP communication, attention kernel
efficiency, memory access patterns, and the gap between peak and achievable HBM
bandwidth.

Do not "improve" them by intuition. Fit them:

1. Run one benchmark on the target hardware with the target engine.
2. `inferpass plan -f plan.yaml --json` for the prediction.
3. Adjust `decode_efficiency` until predicted TPOT matches measured TPOT at the
   same concurrency; adjust `prefill_efficiency` the same way for TTFT;
   adjust `queue_factor` from the TTFT growth between low and high concurrency.
4. Record the triple in the plan file, next to the measurement it came from.

The `calibration report` issue template exists to collect exactly these triples
so the defaults can improve over time.

## 5. Known error sources

Ranked by how badly they can mislead a procurement decision.

| # | Source | Direction | Mitigation |
|---|---|---|---|
| 1 | Efficiency factors are not calibrated for your engine/GPU | ±50% on TTFT/TPOT | Calibrate (see §4) |
| 2 | Prefill estimate uses a linear queue term | Underestimates TTFT under bursty load | Use a simulator for burst analysis |
| 3 | No chunked prefill or speculative decoding; prefix caching is a declared average hit rate, and a working set larger than the pool is estimated at h=0 | Pessimistic if you use them | Declare `prefix_cache`, calibrate; verify hit rate in production |
| 4 | Activation/CUDA-graph memory collapsed into 2 GiB | Optimistic KV pool on long context or big batches | Raise `overhead_gb`, or read the engine's startup log |
| 5 | MoE expert-parallel communication not modelled | Optimistic TTFT/TPOT for large MoE | Calibrate; treat as a lower bound |
| 6 | Peak bandwidth, not achievable bandwidth | Handled by `decode_efficiency` | Keep it a fitted value |
| 7 | SLO checked against steady-state averages, but stated as p95 | Optimistic: real p95 > mean | Treat the SLO verdict as "mean meets it"; the gate is where tails live |
| 8 | No PD disaggregation, no multi-node, no network | Not applicable for single-node plans | Out of scope, stated |
| 9 | Weight bytes ignore embedding replication and quantization metadata | Optimistic for small TP | Use `overhead_gb` as a slack term |
| 10 | Prices are list prices | Optimistic or pessimistic depending on your discount | Override |

If a number matters to a purchase, it must come from a measurement, not from
`plan`. `plan` exists to tell you which measurement is worth running.

## 6. Bibliography

**Method**

- Williams, Waterman, Patterson. *Roofline: An Insightful Visual Performance
  Model for Multicore Architectures.* CACM 52(4), 2009.
  [doi:10.1145/1498765.1498785](https://cacm.acm.org/research/roofline-an-insightful-visual-performance-model-for-multicore-architectures/)
- DistServe: *Disaggregating Prefill and Decoding for Goodput-optimized LLM
  Serving.* The origin of the goodput framing used by NVIDIA's tooling.
- Kaplan et al. *Scaling Laws for Neural Language Models.* The `2N` FLOPs-per-token
  forward-pass count used in F5.
- Little's law, for the closed-loop request-rate assumption in F7.

**Engine and metrics**

- [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm.ai/blog/2025-09-05-anatomy-of-vllm)
- [vLLM KV cache interface](https://docs.vllm.ai/en/v0.9.1/api/vllm/v1/kv_cache_interface.html)
- [vLLM-Omni: GPU memory calculation](https://docs.vllm.ai/projects/vllm-omni/en/stable/configuration/gpu_memory_utilization/)
- [vLLM benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) — the
  `--max-concurrency` guidance and the `kv_cache_size / max_model_len` rule
- [NVIDIA AIPerf: goodput and SLA thresholds](https://docs.nvidia.com/aiperf/v0.13.0/getting-started/ai-perf-comprehensive-llm-benchmarking)
- [IETF draft: benchmarking terminology for AI fabrics](https://www.ietf.org/archive/id/draft-calabria-bmwg-ai-fabric-terminology-02.html) —
  the `Inference_Goodput` definition, which explicitly counts only requests that
  complete without preemption or error

**Metrics and SLO verification**

- [vLLM metrics: KV cache usage and scheduler state](https://docs.vllm.ai/en/stable/design/metrics/)
  — the gauges F13 depends on, and the note that `num_requests_waiting` counts
  requests the scheduler has not admitted

- [vLLM production metrics](https://docs.vllm.ai/en/stable/design/metrics/) —
  every metric name `observe` reads, the TPOT definition, and the note that the
  histogram excludes nothing
- [Prometheus `histogram_quantile`](https://prometheus.io/docs/prometheus/latest/querying/functions/#histogram_quantile)
  — the interpolation and the `+Inf` bucket behaviour implemented in F10
- [Prometheus exposition format](https://prometheus.io/docs/instrumenting/exposition_formats/)
  — the text format `metrics.py` parses

**Benchmark output formats**

- [vLLM `BenchmarkResult` fields](https://docs.vllm.ai/en/v0.10.1/api/vllm/benchmarks/serve.html)
  — `percentiles_ttft_ms` as pairs, `request_goodput`, `total_input`/`total_output`
- [vLLM benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) — the
  TPOT formula, and the note that ITL and TPOT coincide only with standard
  one-token-per-chunk decoding
- [AIPerf JSON export schema](https://docs.nvidia.com/aiperf/reference/json-export-schema)
  — the per-metric `unit` field, the `avg`/`p50`–`p99` block shape, and the
  record/aggregate/derived distinction
- [AIPerf metrics reference](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference)
  — TTFT measured in nanoseconds and displayed in milliseconds
- [GuideLLM metric paths](https://vllm-project.github.io/guidellm/main/guides/warnings/)
  — `time_to_first_token_ms.total`, `request_latency` in seconds, and the
  documented statistic names
- [GuideLLM metrics guide](https://vllm-project.github.io/guidellm/stable/guides/metrics/)
  — the TTFT / ITL / TPOT definitions and the SLO attainment semantics
- [GuideLLM metrics schema](https://github.com/vllm-project/guidellm/blob/main/src/guidellm/benchmark/schemas/metrics.py)
  — `requests_per_second`, `output_tokens_per_second`, `tokens_per_second`,
  `request_goodput`, and the goodput note that it is computed over the same
  measurement window as `requests_per_second`
- [GuideLLM `rate_distribution_from_timings`](https://github.com/vllm-project/guidellm/blob/main/src/guidellm/schemas/base/statistics.py)
  — "computes event rates over time intervals weighted by interval duration",
  which is what makes those fields window-level rather than per-request
- The Fréchet bounds on joint probability (standard result): P(A∩B) is between max(0, P(A)+P(B)−1) and min(P(A), P(B)) — used in F11.

**Prefix caching**

- [Prompt caching for LLMs on Amazon SageMaker AI](https://aws.amazon.com/blogs/machine-learning/how-to-use-prompt-caching-for-llms-on-amazon-sagemaker-ai/)
  — the working-set cliff F15 relies on: 99.4% → 24.9% → 0% hit rate and a
  return to cold-prefill TTFT as soon as the working set exceeds the KV pool.

**Evidence and verification**

- [Metria](https://pypi.org/project/metria/) — an inference-change verifier that
  checks requested → resolved → observed configuration and keeps an evidence
  directory. The 0.7.0 readback follows the same question ("was this the
  configuration that actually ran?") in a lighter form: one JSON, no recipes.
- [llmprobe](https://www.npmjs.com/package/llmprobe) — an engine-conformance
  gate (KLD) with a CI exit code; a gate on the engine's correctness rather
  than on a performance delta.

**Workload shape**

- [vLLM metrics: request-level histograms](https://docs.vllm.ai/en/latest/design/metrics/)
  — `vllm:request_prompt_tokens` and `vllm:request_generation_tokens` as
  histograms of per-request token counts; the source of the production p50 in
  F16.
- [XPerf: agentic benchmark variance](https://platformxlab.github.io/papers/agentic-bench.pdf)
  — the same prompt and seed still produce different agent call counts; a
  benchmark's workload specification is part of its result.
- [GPU Smith: LLM workload trace selection and replay loss matrix](https://gpusmith.com/articles/en/pdfs/llm-workload-trace-selection-replay-loss-matrix.pdf)
  — synthetic prompts lose prefix sharing, Poisson re-timing loses burstiness;
  most replay loss comes from the harness, not the file.

**Hardware**

- [NVIDIA H100 product page](https://www.nvidia.com/en-us/data-center/h100/)
- [H100 datasheet (PNY mirror, with sparsity footnotes)](https://www.pny.com/File%20Library/Company/Support/Product%20Brochures/NVIDIA%20Data%20Center%20GPUs/english/nvidia-h100-datasheet.pdf)

## 7. Landscape sources

The competitor claims in [LANDSCAPE.md](LANDSCAPE.md) come from:

- <https://pypi.org/project/llm-d-planner/>
- <https://pypi.org/project/llmtest-perf/>
- <https://github.com/vllm-project/perf-eval>
- <https://vllm-project.github.io/2026/07/16/keeping-vllm-production-quality.html>
- <https://docs.vllm.ai/en/latest/benchmarking/dashboard/>
- <https://electromech.cloud/llm-infrastructure-planning-tool/>
- <https://crates.io/crates/llmfit/0.9.35>
- <https://vllm-sr.ai/docs/fleet-sim/use-cases/>
- <https://machine.dev/docs/use-cases/language-model-arena/>
- <https://pypi.org/project/metria/>
- <https://www.npmjs.com/package/llmprobe>
- <https://arxiv.org/html/2606.11690>
- <https://timurista.github.io/unalloc/paper/unalloc-case-studies.pdf>
- <https://aws.amazon.com/blogs/machine-learning/how-to-use-prompt-caching-for-llms-on-amazon-sagemaker-ai/>
- <https://www.lmsys.org/blog/2026-12-04-sglang-v1>
- <https://llm-d.ai/blog/llm-d-v0.8-from-platform-to-control-plane>
- <https://developer.nvidia.com/blog/run-any-inference-engine-in-its-own-container-with-a-more-modular-dynamo/>
- <https://aws.amazon.com/blogs/machine-learning/introducing-amazon-sagemaker-hyperpod-inference-gateway/>
- <https://inferencex.semianalysis.com/blog/ultra-high-interactivity-on-nvidia>
- <https://platformxlab.github.io/papers/agentic-bench.pdf>
- <https://gpusmith.com/articles/en/pdfs/llm-workload-trace-selection-replay-loss-matrix.pdf>
- <https://arxiv.org/html/2603.16054>
- <https://docs.vllm.ai/en/latest/design/metrics/>
- <https://www.issoh.co.jp/tech/details/17007/>
- <https://greptime.com/blogs/2026-05-09-opentelemetry-genai-semantic-conventions>
