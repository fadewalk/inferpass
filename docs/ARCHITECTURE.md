# Architecture

How the pieces fit, what each module is allowed to know, and where to add code
without breaking the invariants.

The whole system is ~2k lines of Python with one third-party dependency
(PyYAML). That is a design constraint, not an accident: a release gate has to run
inside a locked-down CI container, offline, with no daemon.

## 1. Shape

```
                        ┌──────────────────────────┐
   plan.yaml  ─────────▶│  schema.py               │  parse + validate
                        │  dataclasses, no I/O     │  (fail fast, name the field)
                        └────────────┬─────────────┘
                                     │ Plan
                                     ▼
  catalog.py  ────────▶ ┌──────────────────────────┐
  GPUs, models          │  estimator.py            │  roofline + constraints
  (fill defaults)       │  pure functions          │  → Estimate
                        └────────────┬─────────────┘
                                     │ Estimate
                                     ▼
                        ┌──────────────────────────┐
                        │  report.py               │  Markdown / dict
                        └────────────┬─────────────┘
                                     ▼
                              stdout / -o file

  /metrics snapshot ──▶ ┌──────────────────────────┐      ┌──────────────┐
  (Prometheus text)     │  metrics.py → observe.py │◀─────│ plan.yaml /  │
                        │  histogram → quantile    │      │ plan --json  │
                        └────────────┬─────────────┘      └──────────────┘
                                     │ Observation
                                     ▼
                              report.py → exit 0/1
                                     ▲
                                     │ Headroom (KV gauge + plan capacity)
                                   headroom.py

  bench-*.json ───────▶ ┌──────────────────────────┐
  (vLLM, GuideLLM,      │  bench.py                │  normalize foreign
   AIPerf)              │  heuristic JSON walker   │  output → BenchResult
                        └────────────┬─────────────┘
                                     │ BenchResult ×2
                                     ▼
                        ┌──────────────────────────┐      ┌──────────────┐
                        │  gate.py                 │◀─────│ baseline.py  │
                        │  direction + bootstrap   │      │ SQLite store │
                        └────────────┬─────────────┘      └──────┬───────┘
                                     │ GateResult                │ history
                                     ▼                           ▼
                              report.py → exit 0/1        trend.py (sequence)
                                                                 │ MetricTrend ×4
                                                                 ▼
                                                          report.py → exit 0/1
```

Everything above `report.py` is pure: no clock, no network, no filesystem. All
I/O lives in `cli.py`, `baseline.py` and `bench.py` (reading a JSON file).

## 2. Module contracts

| Module | Owns | Must not |
|---|---|---|
| `schema.py` | The config contract: `Plan`, `ModelSpec`, `HardwareSpec`, `SLOSpec`, `WorkloadSpec`, `Options`; `validate_plan` | Compute anything. Import `estimator` |
| `catalog.py` | Reference data for GPUs and models; default filling | Validate user input (that is schema's job) |
| `estimator.py` | The model: memory, latency, constraints, goodput, cost, bottleneck | Read files, print, exit |
| `metrics.py` | Prometheus text → samples; `histogram_quantile` and `ratio_below` | Know about vLLM, files, or verdicts |
| `observe.py` | Live metrics + a plan → `Observation`, then `Check`s against what was promised | Read files itself (cli does), or re-implement engine internals |
| `headroom.py` | "How much is left now": KV occupancy → remaining concurrency, verdict | Guess when the service is idle or the gauge is missing |
| `bench.py` | Turning unknown benchmark JSON into one `BenchResult` | Judge. Know about thresholds |
| `readback.py` | `declared` vs `observed` server fields → `FieldCheck`s; spelling-only normalization | Compare non-scalar values; decide the verdict |
| `workload.py` | Production length histograms vs the benchmark's mean token counts → `TrafficComparison` | Judge the release (a different workload caps at WARN, never FAIL) |
| `baseline.py` | Persisting `BenchResult` rows, reading the latest by name, reading a name's history | Interpret metrics |
| `gate.py` | The verdict for two runs: direction, delta, bootstrap CI, severity, reasons | Know about YAML, files, argparse or history |
| `trend.py` | The verdict for a sequence: consecutive-step counting, per-metric budgets, `creep`/`stable`/`improving`/`insufficient` | Read files, know about plans or SLOs, decide severity for a single step |
| `report.py` | Rendering `Estimate` / `GateResult` to Markdown | Compute numbers |
| `cli.py` | Argument parsing, file loading, error → exit code mapping | Contain model logic |

Dependency direction is strictly downward: `cli → {schema, catalog, estimator,
bench, gate, baseline, trend, metrics, observe, headroom, readback, workload, report}`. `metrics` imports
nothing from the package, so it can be tested against raw text. `trend` imports `bench` only, so it can
be tested with plain objects. `estimator` imports `schema` and `catalog`.
Nothing imports `cli`.

## 3. Flows

### 3.1 `plan`

```
cli: read YAML
  → plan_from_dict()        raises ConfigError with the field name
  → validate_plan()         23 numeric checks, all divisors guarded
  → resolve_gpu()           fills vram/bw/tflops/price from catalog, keeps overrides
  → resolve_model()         fills layers/kv_heads/head_dim from catalog
  → peak_flops(hw, dtype)   FP8 pipe if present, else BF16 + a note
  → estimate()               memory → prefill → decode → constraints → goodput/cost
  → render_plan()           Markdown table, or to_dict() for --json
```

The constraint solve is the interesting part: each SLO constraint is solved
analytically for `c`, memory gives a fourth bound, and the minimum wins. The name
of the losing-but-minimum term becomes `bottleneck`, which is what the report
prints and what a reviewer actually reads.

### 3.2 `gate`

```
parse baseline ─┐
                ├─▶ for each metric in METRICS:
parse candidate ┘      value = metrics()[key] (or extra[...] for cost)
                       delta = (cand − base) / base
                       ci    = bootstrap over raw samples at p95 (if ≥20 samples)
                       severity = _judge(delta, direction, threshold, ci)
                   readback (optional): declared vs observed, caps PASS at WARN
                   traffic  (optional): benchmark shape vs production, caps PASS at WARN
                   any FAIL → FAIL (exit 1)
                   any WARN → WARN (exit 0)
                   all missing → WARN
                   else → PASS
```

The readback step is applied after the metric verdict and can only *lower* a
PASS to WARN: a declared server field that `observed` does not confirm means
the benchmark judged another configuration, not that the change regressed.

`_judge` is three-band and directional:

| Condition | Verdict |
|---|---|
| Within threshold, or moving the good way | `ok` |
| Beyond threshold, beyond 2×, CI excludes zero | `fail` |
| Beyond threshold but ≤2×, or CI includes zero | `warn` |
| Beyond threshold, no raw samples, beyond 2× | `fail` |

The "and" is the whole design: a 34% regression measured on 40 requests is a
warning, because the p95 interval still touches zero. A gate that fires on noise
gets deleted from the pipeline, and then protects nothing.

### 3.3 `baseline save` / `gate --baseline-name`

```
save:   BenchResult → to_dict() → JSON → SQLite row (name, created_at, fingerprint, metrics_json)
latest: SELECT ... WHERE name = ? ORDER BY id DESC LIMIT 1 → BenchResult
```

The fingerprint is the plan hash, stored but not enforced. It answers "was this
baseline measured under the same config?" without blocking a legitimate re-baseline.

### 3.4 `trend`

```
history(name) → rows in id DESC → reverse() → chronological BenchResult list
             → analyze(records, threshold=None, min_run=3)
                 for each of ttft_p95_ms / tpot_p95_ms / output_throughput /
                 cost_per_million_output_tokens:
                   walk backwards from the latest run; a step is "worse" if it
                   moves against `direction` at all (no minimum size: sizing a
                   single step is the gate's job, and a flat step breaks the run)
                   run_length = the run ending at the latest measurement
                   run_pct    = change across that run
             → MetricTrend ×4 → render_trend → exit 0/1 (--fail-on-creep)
```

Three decisions worth stating: only the run ending at the latest measurement
counts, so a service that recovered is not drifting; a flat step ends the run,
because "no change" is not evidence of direction; and the run total must exceed
the budget as well as the step count (`min_run`), so a 3-step run that nets 2% is
noise. `improving` is reported, never failed — the gate is where a change gets
rejected, and a trend can only refuse to bless a sequence.

### 3.5 `observe`

```
read --metrics → metrics.parse → buckets → quantile(0.95) per histogram
              → ratio_below(ttft_slo), ratio_below(tpot_slo) → Fréchet bounds
              → counters: delta vs --previous, or total vs --uptime-seconds
              → cost: hourly_cost × window / tokens
              → load_expectation(--expect) → expected p95s and $/M
              → compare(tolerance) → MATCH | WORSE | BETTER | UNKNOWN
              → report.py → exit 0/1  (and --save writes a BenchResult)
```

Two constraints worth stating: the joint attainment is printed as a **range**,
because two one-dimensional histograms do not contain the correlation; and when
a counter goes backwards the rate becomes `None` with a note, never a number
averaged across a restart.

### 3.6 `headroom`

```
plan + estimate              → max_concurrency, KV pool, watermark, bottleneck
snapshot                     → kv_usage, running, waiting
slots    = running × (watermark − kv_usage) / kv_usage
verdict  = saturated  if waiting > 0 or kv_usage >= watermark
         | tight      if headroom_pct < --tight-below
         | ok         | unknown
```

`unknown` is a first-class answer here: no snapshot, no KV gauge, or an idle
service all mean "the ratio carries no information", and the report says which.
An idle service is the important one — 0/0 looks like infinite capacity.

## 4. Invariants

These hold everywhere and are the things to check when changing code:

1. **A `Plan` that passed `plan_from_dict` cannot divide by zero.** Every check in
   `validate_plan` exists to protect a divisor or an SLO comparison.
2. **`estimate()` never prints and never exits.** Errors are exceptions; the CLI
   maps them to exit 2.
3. **`gate.compare()` never reads a file.** It takes two `BenchResult` objects.
   This is what makes it testable without fixtures.
4. **Exit codes are a contract:** `0` = PASS or WARN, `1` = FAIL, `2` = usage or
   config error. CI depends only on this.
5. **A metric absent from both sides is omitted, not zero-filled.** A missing
   row must never look like a pass.
6. **Goodput counts only SLO-compliant work.** If the SLO is infeasible, it is 0.
7. **`trend` never mutates or re-baselines.** It reads the same rows `gate`
   already trusts; accepting a new normal is a separate `baseline save`.
8. **`gate` never looks at history and `trend` never looks at plans.** Two
   verdicts, two inputs, no cross-talk: a single step cannot be excused by a
   long trend, and a long trend cannot be dismissed by a single pass.
9. **`observe` never fabricates a metric.** A missing histogram yields `None`
   plus a note; an unknown expectation yields `UNKNOWN`, never `MATCH`. The
   difference between "healthy" and "not measured" is the whole point.
10. **`observe` reads the engine's own numbers.** It does not re-derive TTFT or
    TPOT from tokens: vLLM already records them, and a second definition would
    disagree at exactly the moments that matter.
11. **`headroom` never reports a number it cannot support.** Idle, missing gauge
    or missing plan capacity all produce `unknown` with a reason, never `ok`.
12. **Units are read, never assumed.** In our own types the unit lives in the
   name (`_ms`, `_s`, `_gb`, `_gbps`, `_tflops`, `usd_per_million_*`). In a
   benchmark file the unit comes from the file: AIPerf's per-metric `unit`, the
   `_ms` suffix on vLLM and GuideLLM fields, and `request_latency` as the
   documented exception in seconds. A value whose unit cannot be established is
   dropped with a note — 800 ms and 0.8 s pass the same threshold.
13. **Parsing evidence travels with the verdict.** `BenchResult.notes` records
   what was interpolated, converted or guessed; `gate` merges those into its
   reasons and prints the detected layout on both sides. A verdict whose inputs
   were guessed by field name must not look like one whose inputs were read
   from a known schema.
14. **What was running is part of the evidence.** When `gate --readback` is
   given, every declared server field must be confirmed by `observed`, and the
   candidate benchmark's model must match `observed.model` when both exist. A
   mismatch or an unobserved field caps the verdict at WARN; it never fails a
   release, because a wrong claim is not a regression. The report always states
   the readback status — `not provided` is printed, not omitted.
15. **A cache hit rate is a claim about the working set.** `plan` only trusts a
   declared `prefix_cache.hit_rate` while `working_set_tokens` fits the KV pool
   at `kv_watermark`. A larger working set is a cliff, not a slope: the
   estimator uses `h = 0`, says so in the notes, and records `fits: false` in
   the JSON rather than interpolating a partial hit rate.
16. **A benchmark that is not shaped like production is not a verdict about
   production.** With `gate --traffic`, the candidate's mean prompt and output
   lengths must sit within a factor of 2 of the production p50 read from the
   `vllm:request_prompt_tokens` / `vllm:request_generation_tokens` histograms.
   A dimension that is shorter, longer or unmeasured caps the verdict at WARN
   and says which; it never fails a release, because the benchmark is not
   wrong — it is answering about a different workload.

## 5. Extension points

| Want to add | Touch | Watch out for |
|---|---|---|
| A new benchmark format | `bench.py`: a `_read_<tool>()` reader plus a branch in `detect_layout()`; touch `TTFT_KEYS` / `TPOT_KEYS` only for files with no markers | Return `None` and append to `result.notes` when a value cannot be unit-normalized. Keep the generic fallback: it must announce itself, not raise |
| A new GPU | `catalog.py` `GPUS` row + alias | Dense numbers only; include the datasheet link in the PR |
| A new model | `MODELS` entry: params, layers, hidden, kv_heads, head_dim; `active_params_b` for MoE; `use_mla` for latent attention | Verify `kv_heads × head_dim` against the HF config's `num_key_value_heads × head_dim` |
| A new metric in the gate | `gate.METRICS` tuple + `_metric_value` if it lives outside `metrics()` | Declare its direction. A metric without a direction is a bug |
| A new estimator term | `estimator.estimate()` + a formula entry in `REFERENCES.md` + a test that pins the direction of the effect | Never add a magic constant without a calibration note |
| A new cost basis | `schema.Options.cost_basis` + `estimate()` billing block | Update F8 in REFERENCES.md |

## 6. Deliberate omissions

| Not done | Why |
|---|---|
| No `pydantic` / `click` / `rich` | A CI container should need `pip install` and nothing else. One dependency, PyYAML |
| No async, no threads | The workload is one plan and two JSON files; concurrency would add failure modes for no throughput |
| No server / API | The gate is a process that exits. A service would need auth, multi-tenancy, storage — a different product |
| No plugin system | Three parsers in one file are easier to read than a registry. Add the registry when there are ten |
| No automatic re-baselining | Re-baselining after a failure is how regressions become the new normal. It stays a human decision |
| No CI workflow in this repo | The local test suite is the gate; the user runs it. See `inferpass gate --help` for wiring it in their pipeline |

## 7. Testing strategy

- `tests/test_estimator.py` — model behaviour: fit, TP scaling, monotonicity
  (tighter SLO never increases concurrency), sweep ordering.
- `tests/test_gate.py` — end-to-end on the three example benchmark files:
  self-comparison passes, moderate regression warns, large regression fails, CI
  is reported, all-missing is never a pass.
- `tests/test_correctness.py` — one test per correction made in 0.2: FP8 compute,
  no-FP8 hardware, cost basis, infeasible SLO, attention FLOPs, validation,
  MLA refusal, throughput fallback, p95 bootstrap.

Rule: a bug fix gets a test that fails before the fix. A new formula gets a test
that asserts the *direction* of its effect, not just a number.

## 8. Security and blast radius

- Reads two files given on the command line; writes one Markdown/JSON file and one
  SQLite database. No network, no subprocess, no eval.
- YAML is parsed with `safe_load`.
- The SQLite path comes from `--db` or `INFERPASS_DB`; no path is derived from
  file content.
- Reports contain model names and numbers only — no prompts, no tokens, no URLs.
  Safe to paste into a PR.
