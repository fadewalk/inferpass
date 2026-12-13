# How inferpass computes goodput, headroom and cost

This document is the specification behind the numbers. It exists so that a
reviewer can argue with the model instead of trusting a black box, and so that
two teams comparing results are at least comparing the same definitions.

## 1. Goodput, not throughput

Throughput counts every completed request. Goodput counts only the requests
that finished **inside the latency objective**.

```
goodput (req/s) = completed requests that met TTFT and TPOT within the window
                  ────────────────────────────────────────────────────────────
                                      elapsed seconds
```

A configuration that doubles throughput while pushing p95 TTFT from 400 ms to
900 ms has not improved anything a user can feel. Every capacity number in
inferpass is therefore derived from the largest concurrency that still satisfies
both SLOs, never from peak throughput.

## 2. Symbols

| symbol | meaning | unit |
|---|---|---|
| `P` | total parameters | count |
| `P_active` | active parameters per token (MoE) | count |
| `L` | layers | count |
| `n_kv` | KV heads | count |
| `d_head` | head dimension | count |
| `b` | bytes per element (fp16/bf16 = 2, fp8 = 1, int4 = 0.5) | bytes |
| `W` | weight bytes = `P · b` | bytes |
| `K` | KV bytes per token = `2 · L · n_kv · d_head · b` | bytes/token |
| `BW` | HBM bandwidth | bytes/s |
| `F` | dense BF16 FLOPS | FLOP/s |
| `tp` | tensor parallel degree | count |
| `c` | concurrent sequences | count |
| `ctx` | average context held during decode = `prompt + output/2` | tokens |

## 3. Memory

```
W_gpu = W / tp
usable = VRAM · gpu_mem_util − W_gpu − overhead
max_tokens_in_kv = usable / K
max_seqs_by_memory = max_tokens_in_kv · kv_watermark / (prompt + output)
```

`gpu_mem_util` defaults to 0.90 and `kv_watermark` to 0.95: vLLM pre-allocates a
KV pool at startup, and running it to exactly 100% causes preemption rather than
extra throughput.

If `usable <= 0` the model does not fit and the tool refuses to print a plan
instead of returning a plausible-looking zero.

## 4. TTFT (prefill, compute bound)

```
prefill_flops = 2 · P_active · prompt_tokens
ttft_base = prefill_flops / (F · tp · prefill_efficiency)
ttft(c)   = ttft_base · (1 + queue_factor · (c − 1) / 8)
```

The queue term is an empirical stand-in for scheduler and prefill contention. It
is the weakest part of the model and the first thing to calibrate: run the same
workload at concurrency 1, 8, 32 and fit `queue_factor` from the observed TTFT.

## 5. TPOT (decode, bandwidth bound)

Every generated token requires reading all weights plus the KV cache of every
in-flight sequence:

```
tpot(c) = (W/tp + c · K · ctx / tp) / (BW · decode_efficiency) · 1000   [ms]
```

This is why batch size helps and hurts at the same time: larger `c` amortises
the weight read but grows the KV read linearly. The crossover is the entire
economics of LLM serving.

## 6. The binding constraint

Each SLO is solved for `c` analytically:

```
c_ttft = 1 + 8/queue_factor · (SLO_ttft / ttft_base − 1)
c_tpot = (SLO_tpot/1000 · BW · decode_eff · tp − W) / (K · ctx)
c_mem  = max_seqs_by_memory
c_cap  = options.max_num_seqs
```

```
max_concurrency = floor(min(c_ttft, c_tpot, c_mem, c_cap))
bottleneck      = argmin(...)
```

Naming the bottleneck is the point. "Add GPUs" is the right answer for
`kv_memory`, the wrong answer for `tpot_slo` (try FP8 or higher TP first), and a
waste of money for `max_num_seqs_cap` (just raise the flag).

If even `c = 1` misses the SLO, the plan is reported as `infeasible_slo` rather
than silently clamped.

## 7. Cost

```
e2e         = ttft + tpot · output_tokens
goodput_req = c / e2e
goodput_out = goodput_req · output_tokens
usd_per_m_output = hourly_usd · count · 1e6 / (goodput_out · 3600)
usd_per_m_total  = hourly_usd · count · 1e6 / (goodput_req · (prompt+output) · 3600)
```

Two deliberate choices:

1. **Output tokens are the denominator by default**, because that is the basis
   most API price lists use and the basis a product team budgets against.
2. **Prefill tokens are excluded from the output denominator.** They consume
   compute but do not produce billable output. Reporting one blended number
   hides the fact that long prompts can dominate cost at low output lengths;
   `usd_per_m_total` is provided separately when you need that view.

Compare `usd_per_m_output` against an API price only after adding your own
utilisation. A dedicated cluster running at 20% utilisation has an effective
cost five times the number above, which is exactly the gap OpenCost calls
`allocation` vs `usage`.

## 8. The gate

For each metric the tool knows its direction and a threshold:

| metric | direction | default threshold |
|---|---|---|
| TTFT p95 | lower is better | +10% |
| TPOT p95 | lower is better | +10% |
| output throughput | higher is better | −5% |
| request throughput | higher is better | −5% |
| $/1M output tokens (if present) | lower is better | +10% |

```
delta = (candidate − baseline) / baseline · 100
```

Verdicts:

- `OK` — inside the threshold, or moved in the good direction.
- `WARN` — outside the threshold but not conclusive: either the change is
  smaller than 2× the threshold, or the bootstrap interval crosses zero.
- `FAIL` — outside the threshold **and** either larger than 2× the threshold or
  supported by a confidence interval that excludes zero.

The bootstrap resamples the raw per-request TTFT/TPOT arrays 1,000 times, which
is why raw samples matter: without them the verdict is a point estimate and
should be treated as weaker evidence.

`WARN` exits `0` on purpose. A gate that fails on every 11% wobble gets disabled
by the second week; a gate that fails on a 34% regression with a positive
confidence interval earns its place in the pipeline.

## 9. Calibration

1. Deploy the exact configuration you plan to ship.
2. Run three concurrency levels that bracket the expected operating point.
3. Fit `decode_efficiency` from TPOT and `prefill_efficiency` from TTFT at c=1.
4. Fit `queue_factor` from the TTFT growth between levels.
5. Store the run as the baseline. Every later release is judged against it.

## 10. Known error sources

The model intentionally ignores, and therefore mis-estimates, these effects:

- tensor-parallel all-reduce and pipeline bubbles (optimistic at high TP);
- chunked prefill overlapping with decode (pessimistic TTFT under load);
- prefix caching (pessimistic when hit rate is high);
- speculative decoding (pessimistic throughput);
- MoE routing imbalance and expert parallelism (optimistic at high concurrency);
- CUDA graph capture, attention backend differences, driver versions;
- fragmentation and allocator overhead beyond the flat `overhead_gb`.

None of these change the ordering of configurations as much as precision and TP
do, which is why `sweep` is still useful before calibration — but none of them
should be assumed away in a procurement decision.
