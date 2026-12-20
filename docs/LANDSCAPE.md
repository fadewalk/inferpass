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

## 2026-12 re-check: what changed

A second survey of the public landscape, 2026-12-20. The three-layer verdict
did not change; two neighbours appeared in the decision layer and the estimation
layer got more crowded.

- **New neighbour: Metria** (PyPI). Checks requested → resolved → observed
  configuration and exits non-zero on mismatch; keeps an evidence directory;
  recipe profiles for vLLM flags, FP8 KV cache, llama.cpp. Closest thing to
  inferpass on the market. Overlap: "is this the configuration that actually
  ran". Difference: Metria drives a library of recipes; inferpass judges the
  benchmark files a team already ran, plus a stored baseline and a drift
  history. It has no baseline store and no cross-run comparison.
- **New neighbour: llmprobe** (npm, 2026-12-18). An engine-conformance gate
  (KLD over a fixed suite) with a CI exit code — it gates whether an engine is
  correct, not whether a change is a regression. Different question.
- **Estimation is more saturated.** `inference-fleet-sim` (2026-03) adds M/G/c
  and discrete-event simulation with P99 TTFT SLOs and power curtailment. This
  is the fourth capacity workbench after llm-d-planner, LLMcalc, llmfit and
  vLLM Fleet Sim; confirms "do not invest in a better planner".
- **Engines are making upgrades an explicit goal.** SGLang v1.0 (2026-12-04)
  says compatibility and predictable upgrades take priority. vLLM's metrics
  docs now separate `inter_token_latency_seconds` from request-level TPOT — the
  same distinction F14 already makes. Dynamo 1.8 puts the engine in a sidecar.
- **Routing / control plane absorbed SLO and capacity.** llm-d v0.8 ("from
  platform to control plane": Flow Control GA, Workload Variant Autoscaler
  CRD), GAIE SLO-aware routing, SageMaker HyperPod Inference Gateway (scoring
  endpoints on KV use, queue depth, prefix-cache hit rate), and a Kubernetes AI
  Gateway WG. Still a different layer: they route by the SLO, they do not give
  an exit code for a release.
- **Cost methodology got challenged.** *Beyond Per-Token Pricing* (2026-06):
  every public calculator treats GPU utilization as a fixed input; on the same
  H100 effective $/M output tokens spans $0.21–$15.25 (2.5–24× at 1–10 rps,
  36.3× near idle); they ship vllm-cost-meter. unalloc: "token counts are a
  pricing choice, not a measurement". Implication: a $/M number without its
  assumed utilization is an estimate of an estimate — our plan already labels
  the target_qps and says "estimate only".
- **Replay methodology moved.** XPerf: the same prompt and seed gives agent
  call counts differing by 12.9 on average (76%), p95 latency 30% apart across
  runs. GPU Smith: most replay losses come from the harness (synthetic prompts
  lose prefix sharing, Poisson re-timing loses burstiness). SemiAnalysis
  AgentX replays Claude Code sessions (median input 140k, 99.2% cache-hit
  roofline). Shipped in 0.9.0 as `gate --traffic`: the candidate benchmark's
  mean prompt/output length is compared with the production p50 from
  `vllm:request_prompt_tokens` / `vllm:request_generation_tokens`.
- **Prefix cache is a cliff.** AWS (2026-12-07): 99.4% hit rate while the
  working set fits the KV pool, 24.9% one prefix past it, 0% beyond, TTFT back
  at cold-prefill level. Backs the 0.8.0 `cache` block in `plan`.
- **Observability standard is still moving** (OTel GenAI semconv v0.1.0, all
  281 definitions Development; Anthropic OTel tracing GA). One more reason not
  to build a telemetry product on top of it.

New watch item for the stop list: if Metria adds "compare two benchmark files
with thresholds and a history", it reaches the same layer.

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
