# inferpass

**English** | [简体中文](https://github.com/fadewalk/inferpass/blob/main/README.zh-CN.md) · [Website](https://fadewalk.github.io/inferpass/)

**The release gate for LLM inference.** The name is *inference + pass*: estimate goodput, headroom and $/M tokens before you deploy, then block the rollout when a change makes things worse.

Most LLM infrastructure tooling tells you how busy your cluster is. `inferpass` answers the two questions that actually decide a release:

- *Will this configuration meet the SLO at our traffic?* (goodput, not throughput)
- *What does a million output tokens cost on this hardware?*
- *Did the change we just made regress either of them?*

It is a gate, not another dashboard, and not another load generator. It reads the benchmark output that `vllm bench serve`, GuideLLM and AIPerf already produce, and turns it into a Go / No-Go decision with an exit code your CI can use.

```
                    ┌──────────────┐
  plan.yaml  ──────▶│ inferpass    │──────▶ capacity + cost report
                    │    plan      │
                    └──────────────┘
                    ┌──────────────┐
  baseline.json ───▶│ inferpass    │──────▶ PASS / WARN / FAIL (exit 0/0/1)
  candidate.json ──▶│    gate      │
                    └──────────────┘
```

## Documentation

| doc | what it covers |
|---|---|
| [docs/CONFIGURATION.md](https://github.com/fadewalk/inferpass/blob/main/docs/CONFIGURATION.md) | every plan field, defaults, calibration procedure, exit codes |
| [docs/DESIGN.md](https://github.com/fadewalk/inferpass/blob/main/docs/DESIGN.md) | the formulas, the judgment rule, the error bars |
| [docs/REFERENCES.md](https://github.com/fadewalk/inferpass/blob/main/docs/REFERENCES.md) | the source for **every** formula and constant, and when it fails |
| [docs/ARCHITECTURE.md](https://github.com/fadewalk/inferpass/blob/main/docs/ARCHITECTURE.md) | module contracts, data flow, invariants, extension points |
| [docs/LANDSCAPE.md](https://github.com/fadewalk/inferpass/blob/main/docs/LANDSCAPE.md) | what already exists, what is actually left, when to stop |
| [docs/PRODUCT.md](https://github.com/fadewalk/inferpass/blob/main/docs/PRODUCT.md) | users, product ladder, competitive position |
| [CHANGELOG.md](https://github.com/fadewalk/inferpass/blob/main/CHANGELOG.md) | version history |

## Install

```bash
# from the v0.5.0 release — one wheel, no build step
pip install https://github.com/fadewalk/inferpass/releases/download/v0.5.0/inferpass-0.5.0-py3-none-any.whl

# or from a checkout, if you want the tests and examples
pip install -e ".[dev]"
```

Python 3.10+. One runtime dependency: PyYAML. Nothing to compile, no GPU
needed to run the estimator, the gate or the trend analysis.

## 1. Plan before you buy

```bash
inferpass plan -f examples/qwen3-32b-h100.yaml
```

```text
| item                          | value                                              |
| max concurrency within SLO    | 199 (SLO: TTFT ≤ 800 ms, TPOT ≤ 50 ms)             |
| goodput                       | 13.81 req/s · 7,070 output tok/s                   |
| cost                          | $0.12 / 1M output tokens · $0.04 / 1M total tokens |
| bottleneck                    | kv_memory                                          |
```

Only two fields are required when the names exist in the catalog:

```yaml
model:    { name: Qwen3-32B, dtype: fp8 }
hardware: { name: H100-SXM-80GB, count: 1, tp: 1 }
```

Everything else — SLO, prompt/output shape, efficiency factors, price — has an explicit default you can override. `inferpass sweep -f plan.yaml` compares bf16/fp8 × TP 1/2/4/8 and sorts by cost per million tokens.

The estimator is a roofline model: prefill is compute bound, decode is bandwidth bound, KV cache decides how many sequences fit. It is deliberately conservative and **must be calibrated** against a measured run before procurement. [docs/DESIGN.md](https://github.com/fadewalk/inferpass/blob/main/docs/DESIGN.md) explains the design, [docs/REFERENCES.md](https://github.com/fadewalk/inferpass/blob/main/docs/REFERENCES.md) traces every number to a datasheet or a paper, and [docs/LANDSCAPE.md](https://github.com/fadewalk/inferpass/blob/main/docs/LANDSCAPE.md) is honest about which of these calculations someone else already does better.

Most production prompts are mostly a shared prefix. Add a `prefix_cache` block
and the plan stops charging prefill for the cached tokens — but only while the
working set fits the KV pool: past that edge the hit rate collapses (AWS
measured 99.4% → 24.9% → 0%), and `plan` falls back to a cold prefill and
reports a `prefix cache cliff`. On the same H100 at an 8,192-token prompt, an
85% hit rate moves the plan from 8 concurrent requests at 0.83 req/s to 79 at
3.06 req/s. See `examples/qwen3-32b-h100-prefix-cache.yaml` and
`examples/reports/plan-prefix-cache.md`.

## 2. Gate the release

```bash
vllm bench serve --model Qwen/Qwen3-32B --save-result --result-filename cand.json

inferpass baseline save --name qwen3-32b-h100 --file cand.json
inferpass gate --baseline-name qwen3-32b-h100 --candidate next.json
```

```text
# inferpass gate — FAIL

| metric                   | baseline | candidate | delta   | threshold | 95% CI          | verdict |
| TTFT p95 (ms)            | 402.00   | 540.00    | +34.3%  | 10%       | [+18.0, +55.6]  | FAIL    |
| TPOT p95 (ms)            | 31.80    | 36.50     | +14.8%  | 10%       | [+0.9, +33.7]   | WARN    |
| Output throughput (tok/s)| 8,207.00 | 7,180.00  | -12.5%  | 5%        | -               | FAIL    |
```

Exit code is `0` for PASS/WARN and `1` for FAIL, so it drops straight into a pipeline:

```yaml
- name: inference release gate
  run: |
    inferpass gate \
      --baseline-name qwen3-32b-h100 \
      --candidate artifacts/candidate.json \
      --latency-threshold 10 \
      --throughput-threshold 5
```

When the benchmark JSON contains raw per-request samples, the p95 delta gets a bootstrap 95% confidence interval, recomputed at the same percentile the row reports. A regression whose interval crosses zero is downgraded to WARN instead of blocking on noise — in `examples/bench-candidate-warn.json` a 13.2% TTFT increase lands on a CI of [-0.1, +30.7], which is not enough evidence to block.

### What it reads, and what it refuses to assume

The three tools do not describe the same number the same way. vLLM reports
`mean_ttft_ms` and a list of percentiles, AIPerf states a `unit` inside every
metric block, and GuideLLM mixes `*_ms` fields with a `request_latency` in
**seconds**. A parser that matches field names by substring reads all three and
is wrong on at least one.

So the layout is matched first, then every value is converted to milliseconds
using the unit the file itself declares. A value whose unit cannot be
established is dropped with a note, never assumed to be milliseconds — 800 ms
and 0.8 s pass every threshold there is, and they mean different things.

Percentiles come from the reported pairs. A percentile the file did not report
is interpolated only between its reported neighbours and labelled as such; if
the source stops at p90, there is no p95 in the report. Inter-token latency is
never substituted for TPOT: they measure different intervals.

`examples/bench-vllm-real.json`, `examples/bench-aiperf.json` and
`examples/bench-guidellm.json` are one sample per layout. The gate prints the
detected layout on both sides, and caps the verdict at WARN when the two sides
were measured by different tools — a delta that comes from changing the
measurement is not evidence that the change helped.

If a benchmark file also reports SLO-bound goodput (`vllm bench serve --goodput`),
that number is judged as its own row. Throughput holding steady while goodput
falls is the signature of a tail that quietly left the SLO.

A real vLLM pair that fails on goodput alone — throughput and TPOT flat, TTFT only WARN — is in `examples/reports/gate.md`.

### Was this the configuration that actually ran?

A gate compares two benchmark files, and both describe whatever was running. A
flag can fall back silently — an FP8 KV-cache request on a version that does
not support it, an option renamed between releases, a benchmark pointed at the
old replica — and a clean PASS then answers the wrong question.

Pass `--readback` with a small JSON captured from the server the candidate ran
against:

```json
{
  "declared": {"model": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8", "kv_cache_dtype": "fp8", "prefix_caching": true},
  "observed": {"model": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8", "kv_cache_dtype": "auto"}
}
```

Every declared field must be confirmed by `observed`. A mismatched value or a
field the server did not report caps the verdict at WARN and names it —
`examples/readback-mismatch.json` is that `fp8` → `auto` fallback, and the gate
prints `kv_cache_dtype: declared 'fp8' / observed 'auto'`. It never turns a PASS
into FAIL: a wrong claim is not a regression, it is evidence the verdict is
about something else. The report always says whether a readback was provided;
`examples/reports/gate-readback.md` is the rendered WARN.

### Was this benchmark shaped like production?

A benchmark says how a change behaves on the workload it ran. If that workload
is 1,024-token prompts while production's median request is 4,096 tokens, a
clean PASS is a statement about the benchmark, not about production.

`--traffic` takes a Prometheus `/metrics` snapshot from production and compares
its prompt and generation length histograms with the benchmark's mean lengths
(vLLM `total_input` / `total_output` over `completed`):

```bash
inferpass gate --baseline-name qwen3-32b-h100 --candidate cand.json \
  --traffic prod-metrics.txt
```

The example snapshot is a heavy-prompt, short-answer service (p50 1,621 prompt
tokens, 372 output tokens). Against it, `examples/bench-vllm-real.json`
(1,024 in / 1,024 out) matches on prompts but runs outputs 2.75× longer than
production, so the verdict is capped at WARN and the reason says so — rendered
in `examples/reports/gate-traffic.md`. A dimension outside a factor of 2 of the
production p50, or one that could not be measured on both sides, caps a PASS at
WARN; it never turns a PASS into FAIL.

## 3. Catch the drift the gate misses

A gate compares two runs. The failure mode that hurts more is five releases,
each 3% slower: every step passes, and the latency budget is gone by the sixth.

```bash
inferpass baseline save --name qwen3-h100 --file release-1.json
# ... after every accepted release
inferpass trend --name qwen3-h100 --fail-on-creep
```

```text
# inferpass trend — CREEP

| metric                  | first  | latest | cumulative | steps | run total | verdict |
| TTFT p95 (ms)           | 402.00 | 466.00 | +15.9%     | 5     | +15.9%    | CREEP   |
| TPOT p95 (ms)           | 31.80  | 33.80  | +6.3%      | 5     | +6.3%     | STABLE  |
| $/1M output tokens      | 0.12   | 0.14   | +15.9%     | 5     | +15.9%    | CREEP   |
```

The rule: three or more consecutive steps in the same direction, totalling more
than the metric's budget (10% for latency and cost, 5% for throughput). A
recovery breaks the run, so one bad release does not poison the history.

This is the only feature that needs the store to have a *history* — which is why
the store exists at all, and the one thing none of the tools in
[docs/LANDSCAPE.md](https://github.com/fadewalk/inferpass/blob/main/docs/LANDSCAPE.md) do, because they only ever look at two runs.

A reproducible example is in [examples/reports/trend.md](https://github.com/fadewalk/inferpass/blob/main/examples/reports/trend.md);
regenerate it with `./examples/trend-demo.sh` (no GPU, no network).

## 4. Verify the promise after deploy

`plan` is a prediction. One snapshot from the running service is enough to check
whether it held:

```bash
curl -s localhost:8000/metrics > snap.txt
inferpass observe --metrics snap.txt --expect examples/qwen3-32b-h100.yaml --uptime-seconds 3600
```

```text
# inferpass observe — WORSE

| metric              | expected | observed | delta  | verdict |
| TTFT p95 (ms)       | 362.74   | 419.51   | +15.7% | WORSE   |
| TPOT p95 (ms)       | 27.44    | 28.12    | +2.5%  | MATCH   |
| $/1M output tokens  | 0.12     | 0.12     | +1.8%  | MATCH   |

SLO attainment: TTFT ≤ 800 ms 99.58%, TPOT ≤ 50 ms 100.00%
```

This is the only check that compares **what you promised** with **what the
service did**. A dashboard answers "how is it now"; this answers "was the plan
right", which is the question that decides between recalibrating the efficiency
factors and rolling back.

Two rules keep it honest: joint SLO attainment is printed as a range, because two
one-dimensional histograms do not contain the correlation; and a counter that
reset between snapshots yields no rate instead of an averaged one.

`--save --name <baseline>` writes the observation into the same store `gate` and
`trend` read, so runtime data and release data share one history.

## 5. Know how much room is left

A latency p95 tells you when it is already too late. This tells you before:

```bash
inferpass headroom -f examples/qwen3-32b-h100.yaml --metrics snap.txt
```

```text
# inferpass headroom — TIGHT

| dimension           | capacity      | now       | headroom            |
| concurrent requests | 199 (plan)    | 165       | +14.5% (23.9 slots) |
| KV cache            | 95% watermark | 83%       | +12.0 points        |
| queue               | 0 waiting     | 0 waiting | -                   |
```

The formula is `running × (watermark − kv_usage) / kv_usage`: how many more
requests of the current average shape fit before the watermark. Two gauges, no
history, no database — which is why it can run as a probe or in a loop.

It refuses to answer when answering would be a lie: an idle service, a missing
KV gauge or a missing plan capacity all yield `unknown` with a reason, never
`ok`. An idle engine is the dangerous case, because 0/0 looks like infinite
capacity. `--fail-on-tight` turns TIGHT into an exit code for a scheduler.

## What it is not

- **Not a benchmark runner.** Use [vLLM bench](https://docs.vllm.ai/en/latest/benchmarking/cli/), [GuideLLM](https://github.com/vllm-project/guidellm) or [AIPerf](https://github.com/ai-dynamo/aiperf). They generate load better than this tool ever will.
- **Not a monitoring system.** Keep Prometheus, DCGM and Grafana. inferpass consumes their conclusions, it does not replace them.
- **Not a cost allocator.** [OpenCost](https://opencost.io/) already splits the GPU bill per namespace. inferpass computes the *unit economics of a configuration* — $/M tokens at a given SLO — which is a different question.
- **Not a simulator.** The numbers are first-pass estimates with a wide error bar. The gate is the part you can trust, because it compares measurements against each other.

## How it fits with the rest of the stack

| Layer | Tool | inferpass's relationship |
|---|---|---|
| GPU telemetry | DCGM Exporter | consumes nothing; capacity assumes healthy hardware |
| Engine metrics | vLLM / SGLang `/metrics` | same signal definitions; `observe` reads a snapshot to check the plan |
| Load generation | vLLM bench, GuideLLM, AIPerf | reads their JSON output |
| Cost allocation | OpenCost + llm-d | complements: allocation vs unit cost |
| Release decision | **inferpass** | the missing Go / No-Go layer |

## Roadmap

- [x] `plan` — capacity, goodput, $/M tokens from a YAML plan
- [x] `sweep` — precision × TP comparison
- [x] `gate` — baseline vs candidate with bootstrap CI
- [x] `baseline` — local SQLite store
- [x] `trend` — cumulative drift across stored baselines
- [x] `observe` — predicted vs actual SLOs from a `/metrics` snapshot
- [x] `headroom` — remaining concurrency from KV occupancy
- [x] Layout-specific readers for vLLM, AIPerf and GuideLLM, with units read
      from the file instead of assumed
- [x] `gate --readback` — declared vs observed server config; a mismatch caps PASS
      at WARN
- [x] `prefix_cache` in `plan` — cached prefill, working-set cliff
- [x] `gate --traffic` — production prompt/output length histograms vs the
      benchmark's shape
- [ ] `gate --plan` — derive SLO thresholds from the plan file instead of flags
- [ ] `headroom` exporter — the same number as a Prometheus gauge, for HPA
- [ ] GitHub Action with PR comment

## Contributing

Small on purpose. The most useful contribution is a **calibration report**: measured
TTFT/TPOT/throughput on real hardware next to what `plan` predicted, so the default
efficiency factors stop being guesses. See [CONTRIBUTING.md](https://github.com/fadewalk/inferpass/blob/main/CONTRIBUTING.md);
security reports go through [SECURITY.md](https://github.com/fadewalk/inferpass/blob/main/SECURITY.md).

## License

MIT.
