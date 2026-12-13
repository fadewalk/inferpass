# Changelog

All notable changes to this project are documented here.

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
