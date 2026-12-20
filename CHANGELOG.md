# Changelog

All notable changes to this project are documented here.

## [0.9.0] - 2026-12-20

Was this benchmark shaped like production?

### Added

- `gate --traffic SNAPSHOT`: reads `vllm:request_prompt_tokens` and
  `vllm:request_generation_tokens` histograms from a Prometheus `/metrics`
  snapshot and compares their p50 with the candidate benchmark's mean prompt
  and output lengths (`total_input / completed`, `total_output / completed`).
  A dimension shorter or longer than 2× the production p50 — or one that could
  not be measured on both sides — caps PASS at WARN and is named in the
  reasons. Exit codes unchanged.
- `workload.py`: snapshot parsing (`parse`), comparison (`compare`) and reason
  text (`describe`). When a histogram has several series (several `model_name`
  values), buckets are summed and a note says so.
- `bench.py` records `prompt_tokens_mean` and `output_tokens_mean` in
  `BenchResult.extra` for vLLM results (persisted with stored baselines).
- `examples/metrics-traffic.txt`, `examples/reports/gate-traffic.md` and
  `tests/test_workload.py` (12 tests).

### Changed

- Every gate report now prints a `traffic:` line — `not provided` when the
  flag is not used.
- `gate` JSON output gains a `traffic` key (`null` when not provided).

## [0.8.0] - 2026-12-20

The cache is a cliff, not a slope.

### Added

- `prefix_cache` block in `plan`: `hit_rate` (required, in `[0, 1)`) and
  `working_set_tokens` (optional). Cached prompt tokens skip prefill; the
  uncached suffix still attends over the whole context. The shared working set
  is counted once, and each active sequence only pays for `uncached + output`.
- Working-set cliff: if `working_set_tokens` exceeds the KV pool at
  `kv_watermark`, the plan falls back to `hit_rate = 0` (cold prefill), keeps
  the original accounting, sets `prefix_cache.fits = false`, and adds a
  `prefix cache cliff` note. When `working_set_tokens` is omitted, `fits` is
  `null` and a note says the pool fit was not checked.
- `prefix_cache` object in `plan --json`, and a `## Prefix cache` section in
  the Markdown plan.
- `examples/qwen3-32b-h100-prefix-cache.yaml`,
  `examples/reports/plan-prefix-cache.md` and `tests/test_cache.py` (11 tests).

### Changed

- `plan --json` now always has a `prefix_cache` key (`null` when unset).
- `sweep` carries the plan's `prefix_cache` block into every precision/TP
  variant.

## [0.7.0] - 2026-12-20

What was running is part of the evidence.

### Added

- `gate --readback FILE`: a small JSON with `declared` and `observed` server
  fields. Every declared key must be confirmed by `observed`; a mismatched value
  or a key the server did not report caps the verdict at WARN and names the
  field. The file is not a collector — it is what `curl /v1/models`, `/metrics`
  labels and `vllm --version` already give you.
- The candidate benchmark's `model` is cross-checked against `observed.model`
  when both exist: a readback captured from another server is caught.
- The gate report always states its readback status (`not provided` included),
  the same way it prints the detected layout.
- `examples/readback-match.json` and `examples/readback-mismatch.json`.

### Notes

- A readback mismatch never produces FAIL. A wrong claim is not a regression;
  it is evidence that the verdict is about something else. Exit codes unchanged.
- Normalization is limited to spelling: numbers compare numerically, strings
  case-insensitively, `model` ignores the org prefix, `engine_version` ignores
  a leading `v`.

## [0.6.2] - 2026-12-14

A metric measured on one side only is not a pass.

### Fixed

- `gate` returned `PASS` with exit `0` when one side was missing a metric the
  other side reported. The row said `MISSING` while the headline said `PASS`.
  `request_goodput` is the realistic case: GuideLLM only computes it when
  latency objectives are configured, so a comparison against an SLO-less run
  had nobody measuring goodput and was reported as a clean pass. This is the
  same failure mode as a silently dropped check, one layer above the parser.
  Any missing row now caps the verdict at `WARN`.
- An empty check set (both files unreadable as benchmarks) could fall through
  to `PASS` depending on how the guard was written; it is now explicit.

### Notes

- Exit code stays `0` for this case. Unmeasured is not the same as failed, and
  blocking a release over a metric nobody ran teaches people to ignore the gate.
  `WARN` carries the doubt, and the reason line names the metric.

## [0.6.1] - 2026-12-14

GuideLLM throughput, without guessing what the field means.

### Added

- `requests_per_second`, `output_tokens_per_second` and `tokens_per_second`
  are read as **window-level** throughput. GuideLLM builds them with
  `rate_distribution_from_timings`, which weights events by interval duration,
  so the mean is throughput over the measurement window rather than a per-request
  rate — a distinction worth a factor of the concurrency.
- `request_goodput` and `slo_attainment` are read when the run configured
  latency objectives, so a GuideLLM file now fills every gate row that a vLLM
  file does.

### Notes

- GuideLLM computes goodput only when objectives are set; absent stays absent
  and is never read as zero.

## [0.6.0] - 2026-12-14

The gate now reads the files the tools actually write.

### Fixed

- **Real vLLM summaries have no `p95_ttft_ms`.** Percentiles arrive as
  `percentiles_ttft_ms`, a list of `(percentile, value)` pairs; the old
  substring matcher skipped them, so TTFT p95 came back empty on real files and
  the check quietly disappeared instead of failing. The parser reads the pairs,
  interpolates a missing p95 between reported neighbours, and labels it.
- **Inter-token latency was being read as TPOT.** They measure different
  intervals — TPOT divides the decode window per output token, ITL is the gap
  between streamed chunks. A file that reports only ITL now produces no TPOT
  row rather than a substituted one.
- **Units were assumed to be milliseconds.** GuideLLM reports
  `request_latency` in seconds next to `*_ms` metrics, and AIPerf states a
  `unit`. Values are now converted from the declared unit, and a value whose
  unit cannot be established is dropped with a note instead of being guessed.

### Added

- Layout detection for vLLM, AIPerf and GuideLLM, with a `generic` fallback that
  says in the report that its fields were matched by name.
- Parse notes surface in `gate` output, merged across both sides, so a verdict
  built on an interpolated or guessed number says so.
- `request_goodput` is judged as its own row when the file reports it
  (`vllm bench serve --goodput`). Throughput flat while goodput falls is the
  signature of a tail leaving the SLO.
- A verdict is capped at WARN when the two sides were measured by different
  tools: a delta from changing the measurement is not evidence about the change.
- Internal order checks: p99 below p95, or p95 below the mean, is flagged
  rather than reported as fact.
- `examples/bench-vllm-real.json`, `examples/bench-aiperf.json`,
  `examples/bench-guidellm.json` — one real sample per layout, used by the tests.

### Notes

- GuideLLM throughput fields are not read yet; the gate reports them as missing
  instead of deriving them from tokens and duration.

## [0.5.0] - 2026-12-13

The live half: how much room is left before latency notices.

### Added

- **`inferpass headroom -f plan.yaml --metrics snapshot`** computes remaining
  concurrency from the KV gauge: `running × (watermark − kv_usage) / kv_usage`,
  with `ok` / `tight` / `saturated` / `unknown`. Two gauges, no history.
- `--tight-below` sets the TIGHT band (default 25%), `--fail-on-tight` turns it
  into an exit code, `--growth-pct-per-hour` estimates hours to the watermark,
  `--json` for probes.
- A non-zero waiting queue outranks the KV number: the queue forms before p95
  breaks, and a queue with KV headroom is still saturation.
- The estimate refuses to answer when the answer would be false: idle service,
  missing KV gauge or missing plan capacity all return `unknown` with a reason.

### Notes

- A single-replica estimate. With several replicas, take the minimum headroom
  across them rather than the average — routing is not balanced enough for an
  average to be safe.

### Packaging

- The package builds a wheel and an sdist (`python -m build`) and both pass
  `twine check`; the CLI entry point works from a clean virtualenv with no
  runtime dependency beyond `PyYAML`.
- README links are absolute so the description renders correctly on the PyPI
  page, where relative paths do not resolve.
- `.inferpass/` (the default baseline store) is ignored by git. It holds runs
  from your own machines and is not part of the source.

## [0.4.0] - 2026-12-13

The other half of the gate: what the plan promised vs what the service did.

### Added

- **`inferpass observe --metrics <snapshot> --expect <plan>`** reads a
  Prometheus text snapshot from a running vLLM, computes TTFT/TPOT p95 and SLO
  attainment, and compares them with the plan's prediction. Writes a report and
  exits 1 when the service is outside tolerance.
- `--previous` + `--window-seconds` measure an interval between two scrapes;
  `--uptime-seconds` gives a lifetime average from a single one. A counter that
  reset yields no rate instead of a wrong one.
- SLO attainment is reported per constraint plus the upper and lower bounds for
  "both", because two one-dimensional histograms cannot know the correlation.
- `--save --name <baseline>` stores the observation in the same SQLite store
  `gate` and `trend` read, so runtime and release data share one history.
- `src/inferpass/metrics.py`: a ~150-line Prometheus text parser and
  `histogram_quantile`, with no client library and no running Prometheus.

### Changed

- `baseline list` formats numbers instead of printing full float precision.

### Notes

- `observe` never guesses: a missing histogram yields `None` with a note, and an
  unreadable expectation yields `UNKNOWN`, never `MATCH`.

## [0.3.0] - 2026-12-13

The first feature that needs history rather than two files.

### Added

- **`inferpass trend --name <baseline>`** detects cumulative drift: three or more
  consecutive steps in the same direction totalling more than the metric's budget
  (10% for TTFT/TPOT/$ per 1M tokens, 5% for throughput). Six releases at +3%
  each pass every gate and end up 16% slower; this is the failure mode the gate
  cannot see by construction.
- `--threshold` overrides every metric's budget, `--min-run` sets the step count,
  `--window` limits the history, `--fail-on-creep` turns detection into an exit
  code for a scheduled job, `--json` for machines.
- A recovery or a flat run ends the streak, so one bad release does not poison
  the history. `improving` is reported and never fails.
- `Cost drift` now works end-to-end: `BenchResult.to_dict()` persists `extra`, so
  a stored baseline keeps `cost_per_million_output_tokens`.

### Changed

- `trend.analyze(threshold=None)` keeps per-metric budgets instead of applying
  one number to metrics with different natural variance.

## [0.2.0] - 2026-12-13

Correctness release. Four numbers that were previously wrong are now right, and
every formula is traceable to a public source.

### Fixed

- **FP8 models now use the FP8 compute roof.** The estimator reused the dense
  BF16 peak for FP8 models, doubling estimated TTFT on Hopper/Blackwell. Parts
  without an FP8 pipe (A100, RTX 4090) keep the BF16 rate and say so in a note.
- **Cost is charged to the GPUs in use, not the whole node.** `cost_basis: tp`
  (default) bills `tp` GPUs; `cost_basis: count` keeps the old node-based view.
  Previously a TP=2 shard on an 8-GPU node was priced like 8 GPUs, which made a
  TP sweep meaningless.
- **Goodput is zero when the SLO is infeasible.** Per the DistServe/AIPerf
  definition, goodput counts only SLO-compliant requests; the old code reported
  throughput at concurrency 1 and a $/M-token figure for work nobody accepts.
- **Bootstrap CI is computed on p95, not the mean.** The verdict compares p95,
  so the interval is now built from p95 deltas (1,000 resamples).
- **Prefill includes the attention term** (`4 · L · n² · H`), so long prompts no
  longer scale linearly in the estimate.

### Added

- `validate_plan`: 23 field-level checks with the offending field in the message.
- `docs/REFERENCES.md` — source, assumption and failure mode for every formula
  and constant.
- `docs/ARCHITECTURE.md` — module contracts, flows, invariants, extension points.
- `docs/LANDSCAPE.md` — competitor table, the remaining gap, shutdown conditions.
- MLA (DeepSeek-style) models are refused explicitly instead of producing a KV
  number that is off by an order of magnitude.
- Example benchmarks now carry 300 raw samples each, enough for a stable p95 CI.

### Changed

- `Estimate` exposes `billed_gpus`; cost fields are `null` when undefined.
- Reports print the cost basis and the number of GPUs billed.

## [0.1.0] - 2026-12-13

First usable cut: the planner and the gate.

### Added

- `inferpass plan` — roofline estimate of KV capacity, TTFT, TPOT, goodput and
  $/M tokens from a single YAML plan.
- `inferpass sweep` — precision (bf16/fp8) × TP comparison, sorted by cost per
  million output tokens.
- `inferpass gate` — direction-aware comparison of a candidate benchmark against
  a baseline, with bootstrap 95% confidence intervals when raw samples exist.
  Exit codes: `0` PASS/WARN, `1` FAIL.
- `inferpass baseline save|list` — local SQLite baseline store, no server.
- `inferpass catalog gpus|models` — built-in hardware and model tables.
- Heuristic parsers for vLLM `bench serve` output, with tolerant key matching
  for GuideLLM and AIPerf.
- Markdown and JSON output for every command; GitHub Actions workflows for CI
  and a reusable release-gate job.

### Known limitations

- Efficiency factors (`decode_efficiency`, `prefill_efficiency`,
  `queue_factor`) are defaults, not measurements. Calibrate before procurement.
- The benchmark parser is heuristic; native GuideLLM/AIPerf schemas are on the
  roadmap.
- No continuous headroom exporter yet; `headroom_vs_target` is per-plan only.
