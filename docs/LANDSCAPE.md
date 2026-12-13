# Landscape: who already does this, and what is actually left

Written 2026-12, after the first release. The point of this document is to make
it uncomfortable to claim novelty. If a section here says "someone already does
this", the roadmap must not spend effort there.

Read this before proposing a feature.

## The three layers

LLM inference observability splits into three layers that are usually confused
with each other:

| Layer | Question it answers | State of the art |
|---|---|---|
| **Telemetry** | How busy is the cluster right now? | Saturated. DCGM, vLLM `/metrics`, Prometheus, Grafana |
| **Estimation** | How much fits on this hardware? | Saturated since 2025. See below |
| **Decision** | Should this change ship? | Crowded at the edges, thin in the middle |

inferpass lives in the third layer. Everything it does in the second layer is
table stakes, not a differentiator.

## Layer 2 is saturated — do not invest here

| Project | What it already does | Overlap with `plan` / `sweep` |
|---|---|---|
| [llm-d-planner](https://pypi.org/project/llm-d-planner/) | GPU memory (weights, KV for MHA/GQA/MQA/**MLA**, activation, overhead), min GPU count, max context, concurrent requests, TTFT/ITL/throughput estimation across GPUs, cost comparison, roofline fallback, Streamlit UI + REST + CLI | **Near-total.** It is more complete than inferpass: MLA support, HuggingFace model pulling, deployment YAML generation |
| [LLMcalc](https://electromech.cloud/llm-infrastructure-planning-tool/) | Browser-only planning: VRAM breakdown, TTFT/TPOT targets, concurrent-user capacity, cloud vs on-prem TCO, 513-model database | High on capacity and cost, no CLI, no CI integration |
| [llmfit](https://crates.io/crates/llmfit/0.9.35) | Rust TUI: which models fit this machine, speed estimation, live local benchmarks, community leaderboard | Overlaps "does it fit", aimed at single-machine / local runtimes |
| [vLLM Fleet Sim](https://vllm-sr.ai/docs/fleet-sim/use-cases/) | Discrete-event simulation of queues, P99 TTFT, SLO compliance fraction, fleet sizing under a CDF workload | **More rigorous than us on queueing**: it simulates, we solve analytically |
| vLLM startup log | Prints KV cache size and maximum concurrency for `max_model_len` on every boot | The single most-used capacity number in practice, free |

Consequence: `plan` exists to make `gate` usable (it produces the SLO budget and
the expected values), not to compete with planners. Any roadmap item that only
improves estimation accuracy should be rejected unless it is needed to interpret
a gate result.

## Layer 3 has neighbours, not equivalents

| Project | What it does | What it does **not** do |
|---|---|---|
| [llmtest-perf](https://pypi.org/project/llmtest-perf/) | Own load generator, YAML workloads, baseline vs candidate table, SLO + regression thresholds, CI-friendly exit, HTML report | Only judges **its own** runs against an OpenAI-compatible endpoint; no $/M tokens; no capacity translation; no engine variety |
| [vLLM perf-eval](https://github.com/vllm-project/perf-eval) + [Performance Dashboard](https://docs.vllm.ai/en/latest/benchmarking/dashboard/) | Official nightly matrix (17 recipes), per-commit perf benchmarks, compare view between two images, regression charts | vLLM-only, Buildkite/internal infra, data lives in their dashboard — **not a gate you can run on your own change** |
| [machine.dev accuracy gate](https://machine.dev/docs/use-cases/language-model-arena/) | Paired McNemar test on accuracy, fails a GitHub Actions job, no hand-tuned threshold | Accuracy only; not latency, throughput or cost |
| [OpenCost](https://opencost.io/) + llm-d | Allocates GPU spend per namespace/workload | Does not tell you $/M tokens **at an SLO**, and has no notion of a release |

The gap that remains is narrow and specific:

1. **It does not generate load.** It reads whatever `vllm bench serve`,
   GuideLLM or AIPerf already produced. That means no dedicated GPU runner is
   required to adopt it — the benchmark you already run becomes evidence.
2. **It converts a delta into a business quantity.** Existing tools say
   "TTFT p95 +34%". inferpass says "+34% latency, −12% output tokens/s, which at
   this configuration is +$0.03 per million output tokens and 40 fewer
   concurrent requests". That translation is what a release review argues about.
3. **The SLO is declared, not implied.** A plan file states the TTFT/TPOT budget
   and traffic shape. The gate can therefore distinguish "slower than last week"
   from "no longer meets the contract".
4. **Engine-neutral.** One JSON normalizer for vLLM, GuideLLM and AIPerf; the
   judgment layer does not care which engine produced the numbers.
5. **It reads the sequence, not the pair.** Every tool above compares two runs,
   or one run against a fixed threshold. None of them asks how many times in a
   row the service got worse. `inferpass trend` fails on cumulative drift: three
   or more consecutive steps in the same direction totalling more than the
   metric's budget. Six releases at +3% each pass every gate and end up 16%
   slower — that is the failure mode SRE teams actually live with, because no
   single change is wrong. It costs one query over the local baseline store,
   which is the only reason that store exists.

None of the five is individually novel. The combination is what is not on the
market as of 2026-12, and (5) is the hardest for the others to copy: a tool that
only ever sees two files has no history to reason about, and asking users to
upload their whole release history is a different product.

## When this project should stop

Honest shutdown conditions. If any of these happens, the reason to exist is gone:

- vLLM's perf-eval ships as a general GitHub Action with pluggable parsers and a
  cost model. (Most likely threat: they already have the data and the dashboard.)
- llm-d-planner adds a "compare two benchmark files" mode with an exit code.
- llmtest-perf adds parsers for foreign benchmark output plus a $/M-token column.

A fourth: llmtest-perf or vLLM's dashboard adds history-based drift detection
over stored runs. Today neither keeps a local baseline store, so this is the
least likely of the four, and the one worth re-checking every quarter.

Watching these four is more useful than watching generic "LLM observability"
startups, which are not in this layer.

## Positioning, in one sentence

> inferpass is the evidence layer between a benchmark and a release decision:
> it reads the numbers you already measured, compares them to a declared SLO and
> a stored baseline, and refuses to let a change ship when it makes latency,
> goodput or unit cost worse.

What it is not, and will not become: a load generator, a dashboard, a tracing
backend, a gateway, a GPU allocator, or a capacity calculator that competes with
llm-d-planner.

## Sources

Every claim above traces to a public page; the list is maintained in
[REFERENCES.md](REFERENCES.md#landscape-sources). Re-check it before each minor
release — this table ages faster than the code.
