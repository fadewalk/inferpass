# Product definition

## One line

**inferpass is the release gate for LLM inference: it tells you whether a
configuration will meet its SLO at your traffic, what it costs per million
tokens, and whether the change you are about to ship makes either worse.**

中文：LLM 推理发布前的决策门禁——上线前就知道 goodput、容量余量和每百万 token 成本，变更后能卡住性能与成本的退化。

## Who it is for

| persona | what they are stuck on | what inferpass gives them |
|---|---|---|
| **AI platform / SRE lead** | "Can we take this new business line?" No one can answer with a number. | headroom at the current SLO, and which pool to expand |
| **Platform engineer running CI** | engine upgrades and quantization changes silently move latency; users find out first | a Go/No-Go with a baseline, a confidence interval and an exit code |
| **Architect / FinOps** | a GPU bill with no unit economics | $/M output tokens for a specific configuration, comparable to API prices |

Buyer is the platform lead. User is the platform engineer. The architect is the
person who forwards the report to finance.

## The gap

The observability layer is crowded: vLLM and SGLang expose metrics, DCGM covers
the hardware, Prometheus and Grafana display it, OpenCost allocates the bill,
Langfuse traces the requests. Every one of those answers *what is happening*.

Nobody ships the layer that answers *should we release this*. Goodput exists as
a benchmark output (`vllm bench serve --goodput`, GuideLLM, AIPerf) and as a
research topic (DistServe and successors), but not as a release decision in a
pipeline. Cost exists as allocation (OpenCost) but not as unit economics at a
given SLO.

The gate compares two runs; `trend` compares a sequence; `observe` compares a
prediction with the live service. None of them is a dashboard: the first answers
"is this change acceptable", the second "is this service quietly getting worse",
the third "was the plan right". All three are absent from the tools above, which
only ever look at one run at a time.

That is the wedge: **the decision layer between measurement and action.**

## Three-step product ladder

```
  1. plan/sweep            2. gate + trend           3. observe + headroom
  ─────────────            ───────────────           ─────────────────────
  no cluster needed   →    one GPU job in CI    →    live snapshot + exporter
  pip install              exit code                 predicted vs actual
  free, PLG entry          the habit, stickiness      the platform, revenue
```

1. **Free entry.** A YAML in, a capacity and cost report out. Zero infrastructure.
   This is the only way to acquire strangers: no cluster, no agent, no signup.
2. **The habit.** Same engine wired into CI. `trend` then reads that history and
   fails a release that is only 3% worse than the last one — the one check that
   requires the store, and the reason history compounds instead of piling up.
   Once the baseline lives here and the pipeline blocks on it, replacing the tool
   means losing history and rewriting the process.
3. **The platform.** Continuous headroom, per-tenant quota, multi-cluster views.
   This is where a team edition can be sold.

All three share one metric definition and one judgment engine. Shipping them as
three separate products is how this fails.

## Competitive position

| category | incumbents | why inferpass is not them |
|---|---|---|
| load generation | vLLM bench, GuideLLM, AIPerf | they generate load; inferpass judges the result |
| GPU health | DCGM, PantheonGPU, gpucheck, GPUFit | they grade cards; inferpass grades configurations and releases |
| cost | OpenCost + llm-d, LiteLLM, genai-prices | they allocate spend or price APIs; inferpass computes unit cost at an SLO |
| observability | Langfuse, Phoenix, SigNoz | they answer "what happened"; inferpass answers "may we ship" |
| vendor tooling | NVIDIA AIConfigurator | it is excellent inside NVIDIA's stack; inferpass is neutral across vLLM/SGLang/Triton |

The defensible claim is not a feature. It is **neutrality plus accumulated
baselines**: a vendor cannot credibly gate its own engine, and a new entrant
cannot reproduce a year of measured baselines.

## Adoption path

```
GitHub / PyPI  →  plan on a laptop  →  gate in CI  →  headroom in prod  →  team edition
     (star)         (first value)      (habit)        (platform)          (revenue)
```

Success metrics for the first 12 months, in order:

1. 100 repositories with `inferpass gate` in a workflow (not stars).
2. 20 public baseline histories older than 90 days.
3. 3 external contributors to the estimator calibration.
4. First paid team deployment.

## Business model (later, deliberately)

- **Open core, MIT.** CLI, planner and gate stay free and permissively licensed.
  Adoption is the moat; a crippled free tier kills it.
- **Team edition.** Shared baseline store, SSO, audit trail, multi-cluster
  headroom, PR comments. Priced per cluster, not per token.
- **Not a hosted load generator.** GPU time is a cost sink and a support burden;
  let users bring their own runners.

## Risks

| risk | mitigation |
|---|---|
| teams still release by hand, so there is no process to gate | start with the free planner; the gate follows once they have a baseline |
| estimates are wrong and the tool loses trust | never hide that `plan` is an estimate; make `gate` the trustworthy part |
| vLLM ships its own gate | stay engine-neutral and cross-engine; own the baseline, not the engine |
| benchmark noise creates false failures | confidence intervals, WARN exits 0, 2× threshold for FAIL |
| free users burn GPU time | gate consumes existing benchmark output; it never runs the load itself |

## Non-goals

- A dashboard. Grafana exists.
- A gateway. Higress and LiteLLM exist.
- A tracing backend. Langfuse and Phoenix exist.
- A benchmark runner. vLLM bench, GuideLLM and AIPerf exist.
- A scheduler. llm-d and AIBrix exist.

Every non-goal is a place where a competitor is already better funded. The
product wins by being the one thing none of them want to be: the neutral judge.
