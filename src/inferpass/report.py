"""Markdown rendering. Reports are meant to be pasted into a PR or a review doc."""

from __future__ import annotations

from typing import Any, List

from .estimator import Estimate
from .gate import GateResult
from .headroom import Headroom
from .observe import ObserveResult
from .schema import Plan
from .trend import MetricTrend

VERDICT_BADGE = {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL"}


def _table(headers: List[str], rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def _f(value, digits=2, suffix="") -> str:
    if value is None:
        return "-"
    return f"{value:,.{digits}f}{suffix}"


def _usd(value) -> str:
    if value is None:
        return "-"
    return f"${value:,.2f}"


def render_plan(plan: Plan, est: Estimate) -> str:
    slo = plan.slo
    wl = plan.workload
    fit = "yes" if est.fits else "no"
    pc = est.prefix_cache
    if pc is not None and pc["effective_hit_rate"] > 0:
        seq_note = (
            f"{est.max_seqs_by_memory:,} (at {pc['uncached_prompt_tokens']:,.0f} "
            f"uncached + {wl.output_tokens} output tokens/seq"
            + (
                f", after {pc['working_set_tokens']:,} working-set tokens"
                if pc["working_set_tokens"] is not None
                else ""
            )
            + f", watermark {plan.options.kv_watermark:.0%})"
        )
    else:
        seq_note = (
            f"{est.max_seqs_by_memory:,} (at {wl.total_tokens} tokens/seq, "
            f"watermark {plan.options.kv_watermark:.0%})"
        )
    cache_section: List[str] = []
    if pc is not None:
        if pc["fits"] is None:
            fits_text = "not checked — working_set_tokens not declared"
        elif pc["fits"]:
            fits_text = "yes"
        else:
            fits_text = "no — cliff; estimated at 0% hit rate"
        cache_section = [
            "## Prefix cache",
            "",
            _table(
                ["item", "value"],
                [
                    ["declared hit rate", f"{pc['declared_hit_rate']:.0%}"],
                    ["effective hit rate", f"{pc['effective_hit_rate']:.0%}"],
                    [
                        "working set",
                        (
                            f"{pc['working_set_tokens']:,} tokens"
                            if pc["working_set_tokens"] is not None
                            else "not declared"
                        ),
                    ],
                    ["KV pool at watermark", f"{pc['kv_pool_tokens']:,} tokens"],
                    ["working set fits in KV pool", fits_text],
                ],
            ),
            "",
        ]
    lines = [
        f"# inferpass plan — {est.model} on {est.gpu}",
        "",
        f"> Estimate only. Source: `{plan.source}`. Calibrate efficiency factors "
        "against a measured run before using these numbers for procurement.",
        "",
        "## Verdict",
        "",
        _table(
            ["item", "value"],
            [
                ["fits on hardware", fit],
                ["precision", est.dtype],
                ["tensor parallel", f"TP={est.tp}"],
                [
                    "max concurrency within SLO",
                    f"{est.max_concurrency} (SLO: TTFT ≤ {slo.ttft_ms:.0f} ms, "
                    f"TPOT ≤ {slo.tpot_ms:.0f} ms)",
                ],
                [
                    "goodput",
                    f"{est.goodput_req_s:.2f} req/s · "
                    f"{est.goodput_output_tokens_s:,.0f} output tok/s",
                ],
                [
                    "cost",
                    (
                        f"{_usd(est.cost_per_million_output_tokens)} / 1M output "
                        f"tokens · {_usd(est.cost_per_million_total_tokens)} / 1M "
                        "total tokens"
                        if est.cost_per_million_output_tokens is not None
                        else "n/a — no SLO-compliant traffic at this configuration"
                    ),
                ],
                [
                    "cost basis",
                    (
                        f"{est.billed_gpus} GPU(s) billed at "
                        f"{_usd(est.hourly_cost_usd / max(est.billed_gpus, 1))}/GPU/h "
                        f"(cost_basis={plan.options.cost_basis})"
                    ),
                ],
                ["bottleneck", est.bottleneck],
                [
                    "headroom vs target",
                    (
                        f"{est.headroom_vs_target * 100:+.0f}%"
                        if est.headroom_vs_target is not None
                        else "no target_qps set"
                    ),
                ],
            ],
        ),
        "",
        "## Memory (per GPU shard)",
        "",
        _table(
            ["item", "value"],
            [
                ["weights", _f(est.weight_gb_per_gpu, 1, " GiB")],
                ["KV pool available", _f(est.kv_pool_gb_per_gpu, 1, " GiB")],
                ["KV bytes per token", f"{est.kv_bytes_per_token:,.0f}"],
                ["tokens that fit in KV", f"{est.max_tokens_in_kv:,}"],
                ["sequences that fit in KV", seq_note],
            ],
        ),
        "",
        *cache_section,
        "## Latency",
        "",
        _table(
            ["metric", "at max concurrency", "SLO", "headroom"],
            [
                [
                    "TTFT",
                    f"{est.ttft_ms:.0f} ms",
                    f"{slo.ttft_ms:.0f} ms",
                    f"{slo.ttft_ms - est.ttft_ms:+.0f} ms",
                ],
                [
                    "TPOT",
                    f"{est.tpot_ms:.1f} ms",
                    f"{slo.tpot_ms:.0f} ms",
                    f"{slo.tpot_ms - est.tpot_ms:+.1f} ms",
                ],
                ["end-to-end", f"{est.e2e_ms:.0f} ms", "-", "-"],
                ["prefill only (c=1)", f"{est.ttft_base_ms:.0f} ms", "-", "-"],
            ],
        ),
        "",
        "## Workload",
        "",
        _table(
            ["item", "value"],
            [
                ["prompt tokens", f"{wl.prompt_tokens:,}"],
                ["output tokens", f"{wl.output_tokens:,}"],
                [
                    "target QPS",
                    f"{wl.target_qps}" if wl.target_qps else "not set",
                ],
                ["hourly cost", f"${est.hourly_cost_usd:,.2f}"],
            ],
        ),
        "",
        "## Notes",
        "",
    ]
    lines.extend([f"- {note}" for note in est.notes])
    lines += [
        "",
        "## Next step",
        "",
        "Run a real benchmark and let `gate` narrow the error bar:",
        "",
        "```bash",
        "vllm bench serve --model <model> --save-result --result-filename cand.json",
        f"inferpass baseline save --name {est.model}-{est.gpu} --file cand.json",
        "inferpass gate --baseline cand.json --candidate next.json",
        "```",
    ]
    return "\n".join(lines) + "\n"


def render_sweep(estimates: List[Estimate]) -> str:
    if not estimates:
        return "# inferpass sweep\n\nNo feasible configuration found.\n"
    lines = [
        "# inferpass sweep",
        "",
        "> Sorted by cost per 1M output tokens. Estimates only.",
        "",
        _table(
            [
                "precision",
                "TP",
                "max conc.",
                "goodput (req/s)",
                "output tok/s",
                "TTFT p95-ish",
                "TPOT",
                "$/1M out",
                "bottleneck",
            ],
            [
                [
                    e.dtype,
                    str(e.tp),
                    str(e.max_concurrency),
                    f"{e.goodput_req_s:.2f}",
                    f"{e.goodput_output_tokens_s:,.0f}",
                    f"{e.ttft_ms:.0f} ms",
                    f"{e.tpot_ms:.1f} ms",
                    _usd(e.cost_per_million_output_tokens),
                    e.bottleneck,
                ]
                for e in estimates
            ],
        ),
        "",
        "The cheapest row is not automatically the right one: check that it still "
        "meets the SLO at your target QPS with headroom for burst.",
    ]
    return "\n".join(lines) + "\n"


def render_trend(
    trends: List[MetricTrend],
    name: str,
    records: List[Any],
    threshold: Optional[float],
    min_run: int,
) -> str:
    creep = [t for t in trends if t.verdict == "creep"]
    headline = "CREEP" if creep else "STABLE"
    first_seen = records[0].created_at if records else "-"
    last_seen = records[-1].created_at if records else "-"

    rows = []
    for t in trends:
        rows.append(
            [
                t.label,
                _f(t.first, 2),
                _f(t.last, 2),
                "-" if t.cumulative_pct is None else f"{t.cumulative_pct:+.1f}%",
                str(t.run_length),
                "-" if t.run_pct is None else f"{t.run_pct:+.1f}%",
                t.verdict.upper(),
            ]
        )

    lines = [
        f"# inferpass trend — {headline}",
        "",
        f"- baseline: `{name}`",
        f"- runs: {len(records)} ({first_seen} → {last_seen})",
        f"- rule: {min_run}+ consecutive steps in the same direction, totalling "
        + (
            f"more than {threshold:.0f}% for every metric"
            if threshold is not None
            else "more than 10% for latency/cost and 5% for throughput"
        ),
        "",
        _table(
            ["metric", "first", "latest", "cumulative", "steps", "run total", "verdict"],
            rows,
        ),
    ]

    if creep:
        lines += [
            "",
            "## Why this is a fail",
            "",
            "No single step crossed the gate threshold, which is exactly why it "
            "went unnoticed. The direction is consistent and the total is past "
            "the budget: this is drift, not noise.",
            "",
            "## Suggested action",
            "",
            "1. Compare the earliest and latest runs directly with `inferpass gate`.",
            "2. Bisect across the release list rather than inside one release: "
            "engine version, precision, scheduler flags, driver, node generation.",
            "3. If the drift is accepted, raise the SLO budget explicitly instead "
            "of letting the baseline drift into it.",
        ]
    else:
        lines += [
            "",
            "No metric shows a sustained one-directional drift beyond its budget. "
            "Run this after every accepted release to keep the signal meaningful.",
        ]
    lines += [
        "",
        "> Insufficient means fewer than "
        f"{min_run} usable runs for that metric, not that it is healthy.",
    ]
    return "\n".join(lines) + "\n"


def render_gate(result: GateResult) -> str:
    rows = []
    for check in result.checks:
        delta = "-" if check.delta_pct is None else f"{check.delta_pct:+.1f}%"
        ci = (
            f"[{check.ci_low:+.1f}, {check.ci_high:+.1f}]"
            if check.ci_low is not None
            else "-"
        )
        base = "-" if check.baseline is None else f"{check.baseline:,.2f}"
        cand = "-" if check.candidate is None else f"{check.candidate:,.2f}"
        rows.append(
            [
                check.label,
                base,
                cand,
                delta,
                f"{check.threshold_pct:.0f}%",
                ci,
                check.severity.upper(),
            ]
        )

    if result.readback is None:
        readback_line = "- readback: not provided (the verdict is about the benchmark files as given)"
    else:
        rb = result.readback
        matched = sum(1 for c in rb.checks if c.status == "matched")
        readback_line = (
            f"- readback: `{rb.source_file}` — {matched}/{len(rb.checks)} fields matched"
        )
        problems = [c for c in rb.checks if c.status != "matched"]
        if problems:
            details = []
            for c in problems:
                if c.status == "mismatched":
                    details.append(
                        f"{c.key}: declared {c.declared!r} / observed {c.observed!r}"
                    )
                else:
                    details.append(f"{c.key}: not observed")
            readback_line += " — " + "; ".join(details)

    if result.traffic is None:
        traffic_line = "- traffic: not provided (the verdict is about the benchmark's own workload)"
    else:
        tc = result.traffic
        matched = sum(1 for c in tc.checks if c.status == "matched")
        traffic_line = (
            f"- traffic: `{tc.source_file}` — {matched}/{len(tc.checks)} shapes matched"
        )
        problems = [c for c in tc.checks if c.status != "matched"]
        if problems:
            details = []
            for c in problems:
                if c.status == "unmeasured":
                    details.append(f"{c.key}: not measured on both sides")
                else:
                    details.append(
                        f"{c.key}: benchmark {c.benchmark_mean:,.0f} vs production p50 "
                        f"{c.production_p50:,.0f} ({c.ratio:.2f}×)"
                    )
            traffic_line += " — " + "; ".join(details)

    lines = [
        f"# inferpass gate — {VERDICT_BADGE.get(result.verdict, result.verdict)}",
        "",
        f"- baseline: `{result.baseline_file}` ({result.baseline_layout})",
        f"- candidate: `{result.candidate_file}` ({result.candidate_layout})",
        readback_line,
        traffic_line,
        f"- exit code: `{result.exit_code}`",
        "",
        _table(
            ["metric", "baseline", "candidate", "delta", "threshold", "95% CI", "verdict"],
            rows,
        ),
    ]
    if result.reasons:
        lines += ["", "## Why", ""]
        lines.extend([f"- {reason}" for reason in result.reasons])
    if result.verdict == "FAIL":
        lines += [
            "",
            "## Suggested action",
            "",
            "1. Re-run both sides once to rule out machine noise (same node, same power state).",
            "2. If the regression reproduces, bisect the change: engine version → "
            "precision → scheduler flags → driver.",
            "3. Block the rollout until the delta is back inside the threshold, or "
            "record an explicit, time-boxed exception.",
        ]
    lines += [
        "",
        "> CI is a bootstrap interval over raw per-request samples when the benchmark "
        "provides them; otherwise the verdict is a point estimate and should be "
        "treated as weaker evidence.",
    ]
    return "\n".join(lines) + "\n"


def render_observe(result: ObserveResult) -> str:
    obs = result.observation
    exp = result.expectation
    window = {
        "interval": f"{_f(obs.window_s, 0, 's')} (two snapshots)",
        "lifetime": f"{_f(obs.window_s, 0, 's')} (process lifetime)",
        "none": "not provided",
    }[obs.window_kind]

    rows = []
    for check in result.checks:
        delta = "-" if check.delta_pct is None else f"{check.delta_pct:+.1f}%"
        rows.append(
            [
                check.label,
                _f(check.expected, 2),
                _f(check.observed, 2),
                delta,
                check.verdict,
            ]
        )

    lines = [
        f"# inferpass observe — {result.verdict}",
        "",
        f"- metrics: `{obs.source}`",
        f"- expected: `{exp.source}` ({exp.kind})",
        f"- window: {window}",
        f"- tolerance: ±{result.tolerance_pct:.0f}%",
        "",
        "## Predicted vs observed",
        "",
        _table(["metric", "expected", "observed", "delta", "verdict"], rows),
    ]

    if obs.ttft_slo_ratio is not None or obs.tpot_slo_ratio is not None:
        slo_rows = []
        if obs.ttft_slo_ratio is not None and exp.ttft_slo_ms is not None:
            slo_rows.append(
                [f"TTFT ≤ {exp.ttft_slo_ms:.0f} ms", f"{obs.ttft_slo_ratio * 100:.2f}%"]
            )
        if obs.tpot_slo_ratio is not None and exp.tpot_slo_ms is not None:
            slo_rows.append(
                [f"TPOT ≤ {exp.tpot_slo_ms:.0f} ms", f"{obs.tpot_slo_ratio * 100:.2f}%"]
            )
        if obs.slo_ratio_lower is not None:
            slo_rows.append(["both (lower bound)", f"{obs.slo_ratio_lower * 100:.2f}%"])
        if obs.slo_ratio_upper is not None:
            slo_rows.append(["both (upper bound)", f"{obs.slo_ratio_upper * 100:.2f}%"])
        lines += ["", "## SLO attainment", "", _table(["constraint", "requests"], slo_rows)]
        if exp.attainment is not None:
            target = exp.attainment * 100
            if obs.slo_ratio_upper is None:
                mark = ""
            elif obs.slo_ratio_upper >= exp.attainment:
                mark = "meets"
            else:
                mark = "misses"
            if mark:
                lines += [
                    "",
                    f"Declared target: **{target:.1f}%**. Within the bounds above this "
                    f"observation **{mark}** it.",
                ]

    state = []
    if obs.running is not None:
        state.append(f"running {obs.running:.0f}")
    if obs.waiting is not None:
        state.append(f"waiting {obs.waiting:.0f}")
    if obs.kv_cache_usage is not None:
        state.append(f"KV cache {obs.kv_cache_usage * 100:.0f}%")
    if state:
        lines += ["", "## Service state", "", "- " + ", ".join(state)]

    if result.verdict == "WORSE":
        lines += [
            "",
            "## What this means",
            "",
            "The service is outside tolerance of what `plan` promised. Check the plan's "
            "efficiency factors against a measured run before blaming the deployment: "
            "`prefill_efficiency` and `decode_efficiency` are calibration parameters, "
            "not hardware constants. If they were never calibrated, this file is the "
            "calibration.",
        ]
    elif result.verdict == "MATCH":
        lines += [
            "",
            "## What this means",
            "",
            "Observed metrics are within tolerance of the plan. The efficiency factors "
            "used for this configuration are usable, and the next `plan` on the same "
            "hardware starts from a defensible baseline.",
        ]
    else:
        lines += [
            "",
            "## What this means",
            "",
            "Not enough overlapping metrics to compare. Either the snapshot lacks the "
            "vLLM histograms, the expected file lacks the matching fields, or no window "
            "was given for throughput and cost.",
        ]

    if obs.notes:
        lines += ["", "## Notes", ""] + [f"- {note}" for note in obs.notes]
    return "\n".join(lines) + "\n"


def render_headroom(
    result: Headroom,
    plan: Plan,
    estimate_result,
    eta_hours=None,
) -> str:
    slo = plan.slo
    rows = [
        [
            "concurrent requests",
            _f(result.max_concurrency, 0) + " (plan)",
            _f(result.running, 0),
            "-"
            if result.slots is None
            else f"{result.headroom_pct:+.1f}% ({result.slots:,.1f} slots)",
        ],
        [
            "KV cache",
            f"{result.watermark * 100:.0f}% watermark",
            "-" if result.kv_usage is None else f"{result.kv_usage * 100:.0f}%",
            "-"
            if result.kv_usage is None
            else f"{(result.watermark - result.kv_usage) * 100:+.1f} points",
        ],
        [
            "queue",
            "0 waiting",
            "-" if result.waiting is None else f"{result.waiting:.0f} waiting",
            "saturated" if (result.waiting or 0) > 0 else "-",
        ],
    ]

    lines = [
        f"# inferpass headroom — {result.verdict.upper()}",
        "",
        f"- plan: `{result.source_plan}`",
        f"- metrics: `{result.source_metrics}`" if result.source_metrics else "- metrics: none",
        f"- SLO: TTFT <= {slo.ttft_ms:.0f} ms, TPOT <= {slo.tpot_ms:.0f} ms",
        f"- binding constraint: {estimate_result.bottleneck}",
        "",
        "## Where the room is",
        "",
        _table(["dimension", "capacity", "now", "headroom"], rows),
    ]

    if eta_hours is not None:
        lines += [
            "",
            f"At the given KV growth rate the watermark is about **{eta_hours:.1f} h** away. "
            "Linear growth is an assumption, not a forecast.",
        ]

    if result.verdict == "saturated":
        lines += [
            "",
            "## What this means",
            "",
            "The service is at the wall: KV is at the watermark, or requests are "
            "already queueing. Latency follows within minutes. Add a replica, shed "
            "load, or lower the concurrency cap before the p95 does it for you.",
        ]
    elif result.verdict == "tight":
        lines += [
            "",
            "## What this means",
            "",
            "The remaining concurrency is a small fraction of what is running. This "
            "is the window where a rollout, a retry storm or a traffic bump turns "
            "into an incident: the queue appears before the latency p95 moves.",
        ]
    elif result.verdict == "ok":
        lines += [
            "",
            "## What this means",
            "",
            "There is room at the current footprint. The number to watch is the KV "
            "line, not the latency line — it moves first.",
        ]
    else:
        lines += [
            "",
            "## What this means",
            "",
            "Not enough live signal to answer. Without a snapshot this is only the "
            "plan's capacity; without KV or running counts the ratio is undefined.",
        ]

    if result.notes:
        lines += ["", "## Notes", ""] + [f"- {note}" for note in result.notes]
    return "\n".join(lines) + "\n"
