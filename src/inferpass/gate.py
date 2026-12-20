"""The gate: compare a candidate run against a baseline and return a verdict.

Two things make this more than a diff:

1. Direction-aware thresholds (latency may not grow, throughput may not shrink).
2. Bootstrap confidence intervals on the delta when raw samples are available,
   so a 6% "regression" measured with huge variance is reported as noisy
   instead of blocking a release.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .bench import BenchResult
from .readback import MISMATCHED, UNOBSERVED, Readback
from .workload import TrafficComparison, TrafficShape
from .workload import compare as compare_traffic
from .workload import describe as describe_traffic

METRICS = [
    # (key, label, direction, default threshold %)
    ("ttft_p95_ms", "TTFT p95 (ms)", "lower_better", 10.0),
    ("tpot_p95_ms", "TPOT p95 (ms)", "lower_better", 10.0),
    ("output_throughput", "Output throughput (tok/s)", "higher_better", 5.0),
    ("request_throughput", "Request throughput (req/s)", "higher_better", 5.0),
    (
        "request_goodput",
        "Request goodput (req/s, SLO-bound)",
        "higher_better",
        5.0,
    ),
    (
        "cost_per_million_output_tokens",
        "$ / 1M output tokens",
        "lower_better",
        10.0,
    ),
]


@dataclass
class Check:
    metric: str
    label: str
    direction: str
    baseline: Optional[float]
    candidate: Optional[float]
    delta_pct: Optional[float]
    threshold_pct: float
    severity: str  # ok | warn | fail | missing
    ci_low: Optional[float] = None
    ci_high: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric": self.metric,
            "label": self.label,
            "direction": self.direction,
            "baseline": self.baseline,
            "candidate": self.candidate,
            "delta_pct": None if self.delta_pct is None else round(self.delta_pct, 2),
            "threshold_pct": self.threshold_pct,
            "severity": self.severity,
            "ci_pct": (
                [round(self.ci_low, 2), round(self.ci_high, 2)]
                if self.ci_low is not None and self.ci_high is not None
                else None
            ),
        }


@dataclass
class GateResult:
    verdict: str
    baseline_file: str
    candidate_file: str
    checks: List[Check] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    baseline_layout: str = "generic"
    candidate_layout: str = "generic"
    readback: Optional[Readback] = None
    traffic: Optional[TrafficComparison] = None

    @property
    def exit_code(self) -> int:
        return 1 if self.verdict == "FAIL" else 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            "baseline": self.baseline_file,
            "candidate": self.candidate_file,
            "layouts": {
                "baseline": self.baseline_layout,
                "candidate": self.candidate_layout,
            },
            "checks": [c.to_dict() for c in self.checks],
            "readback": self.readback.to_dict() if self.readback is not None else None,
            "traffic": self.traffic.to_dict() if self.traffic is not None else None,
            "reasons": self.reasons,
        }


def _metric_value(result: BenchResult, key: str) -> Optional[float]:
    if key == "cost_per_million_output_tokens":
        value = result.extra.get("cost_per_million_output_tokens")
        return float(value) if isinstance(value, (int, float)) else None
    if key == "request_goodput":
        # Reported by `vllm bench serve --goodput ...`; absent from tools that
        # do not enforce an SLO while measuring. Absent is not zero.
        value = result.extra.get("request_goodput")
        return float(value) if isinstance(value, (int, float)) else None
    value = result.metrics().get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _raw_for(result: BenchResult, metric: str) -> List[float]:
    if metric.startswith("ttft"):
        return result.raw_ttft_ms
    if metric.startswith("tpot"):
        return result.raw_tpot_ms
    return []


def _quantile(values: List[float], q: float) -> float:
    """Nearest-rank quantile, matching how benchmark tools report p95."""
    ordered = sorted(values)
    index = int(round(q * (len(ordered) - 1)))
    return ordered[min(len(ordered) - 1, max(0, index))]


def _bootstrap_delta_ci(
    base: List[float],
    cand: List[float],
    iterations: int = 1000,
    seed: int = 7,
    q: float = 0.95,
) -> Optional[tuple]:
    """Bootstrap CI on the *p95* delta, not the mean delta.

    The gate compares p95 numbers, so resampling means would answer a different
    question than the one the verdict is based on. Both sides are resampled with
    replacement and the percentile delta is recomputed each iteration.
    """
    if len(base) < 20 or len(cand) < 20:
        return None
    rng = random.Random(seed)
    deltas: List[float] = []
    for _ in range(iterations):
        b = _quantile(rng.choices(base, k=len(base)), q)
        c = _quantile(rng.choices(cand, k=len(cand)), q)
        if b == 0:
            continue
        deltas.append((c - b) / b * 100.0)
    if len(deltas) < iterations // 2:
        return None
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[int(0.975 * len(deltas)) - 1]
    return lo, hi


def _judge(
    delta_pct: float,
    direction: str,
    threshold: float,
    ci: Optional[tuple],
) -> str:
    """Three-band verdict, in this order:

    1. Inside the threshold, or moving in the good direction -> ok.
    2. Beyond the threshold and beyond 2x, with a CI that agrees -> fail.
    3. Beyond the threshold but only moderately so, or with an inclusive CI
       (the sample cannot tell the regression from noise) -> warn.

    The "and" matters: a huge delta measured on three requests is a warn, and a
    small delta with a tight interval is a warn. Only large *and* proven blocks.
    Without raw samples there is no CI, so the 2x rule is the fallback.
    """
    magnitude = abs(delta_pct)
    regressed = delta_pct > 0 if direction == "lower_better" else delta_pct < 0
    if not regressed or magnitude <= threshold:
        return "ok"
    hard = magnitude > threshold * 2.0
    if ci is not None:
        clear = ci[0] > 0 if direction == "lower_better" else ci[1] < 0
        if not clear:
            return "warn"
    return "fail" if hard else "warn"


def compare(
    baseline: BenchResult,
    candidate: BenchResult,
    latency_threshold_pct: float = 10.0,
    throughput_threshold_pct: float = 5.0,
    readback: Optional[Readback] = None,
    traffic: Optional[TrafficShape] = None,
) -> GateResult:
    checks: List[Check] = []
    reasons: List[str] = []

    for key, label, direction, default_threshold in METRICS:
        if key.endswith("_ms"):
            threshold = latency_threshold_pct
        elif "throughput" in key or "goodput" in key:
            threshold = throughput_threshold_pct
        else:
            threshold = default_threshold
        base = _metric_value(baseline, key)
        cand = _metric_value(candidate, key)
        if base is None and cand is None:
            # Neither side reports this metric: stay silent instead of padding
            # the report with rows that carry no information.
            continue
        if base is None or cand is None or base == 0:
            checks.append(
                Check(
                    metric=key,
                    label=label,
                    direction=direction,
                    baseline=base,
                    candidate=cand,
                    delta_pct=None,
                    threshold_pct=threshold,
                    severity="missing",
                )
            )
            continue

        delta = (cand - base) / base * 100.0
        ci = _bootstrap_delta_ci(_raw_for(baseline, key), _raw_for(candidate, key))
        severity = _judge(delta, direction, threshold, ci)
        checks.append(
            Check(
                metric=key,
                label=label,
                direction=direction,
                baseline=base,
                candidate=cand,
                delta_pct=delta,
                threshold_pct=threshold,
                severity=severity,
                ci_low=ci[0] if ci else None,
                ci_high=ci[1] if ci else None,
            )
        )
        if severity == "fail":
            reasons.append(
                f"{label}: {delta:+.1f}% vs baseline (threshold {threshold:.0f}%)"
            )
        elif severity == "warn":
            reasons.append(
                f"{label}: {delta:+.1f}% vs baseline, outside threshold but not conclusive"
            )

    if any(c.severity == "fail" for c in checks):
        verdict = "FAIL"
    elif any(c.severity == "warn" for c in checks):
        verdict = "WARN"
    elif not checks or any(c.severity == "missing" for c in checks):
        # A metric measured on one side only is evidence of nothing. Returning a
        # clean PASS here would tell the reader that goodput held, when in fact
        # nobody measured it — the same failure mode as a silently dropped check.
        # `not checks` means nothing was comparable at all; it must not fall
        # through to PASS either.
        verdict = "WARN"
        missing = [c.label for c in checks if c.severity == "missing"]
        if not missing or len(missing) == len(checks):
            reasons.append("no comparable metrics found in the supplied files")
        else:
            reasons.append(
                "not measured on both sides: "
                + ", ".join(missing)
                + " — an unmeasured metric is not a passing one"
            )
    else:
        verdict = "PASS"

    # How the numbers were read is part of the evidence. A verdict computed from
    # fields that were guessed by name is weaker than one from a known layout,
    # and the reader cannot tell the difference unless we say so.
    if baseline.layout != candidate.layout:
        if verdict == "PASS":
            # A comparison across tools can look like an improvement purely
            # because the measurement changed. Never hand back a clean PASS for it.
            verdict = "WARN"
        reasons.append(
            f"layouts differ ({baseline.layout} vs {candidate.layout}): the two sides "
            "were measured by different tools, so a delta may come from the measurement "
            "rather than the change — run the same tool on both sides"
        )

    # What was actually running is part of the evidence, for the same reason the
    # parser layout is: a clean PASS from a server that did not receive the
    # declared change is a statement about something else. Not a regression —
    # so it caps at WARN, never FAIL.
    if readback is not None:
        readback = readback.with_benchmark_model(candidate.model)
        for field in readback.checks:
            if field.status == MISMATCHED:
                reasons.append(
                    f"readback mismatch: {field.key} declared {field.declared!r}, "
                    f"server reported {field.observed!r} — this run is not testing "
                    "what was declared"
                )
            elif field.status == UNOBSERVED:
                reasons.append(
                    f"readback could not confirm {field.key}: not reported by the "
                    "server"
                )
        if verdict == "PASS" and not readback.verified:
            verdict = "WARN"

    # Workload representativeness, for the same reason: a clean PASS measured on
    # prompts that are not shaped like production is a statement about the
    # benchmark, not about production. Still caps at WARN, never FAIL.
    traffic_result: Optional[TrafficComparison] = None
    if traffic is not None:
        traffic_result = compare_traffic(candidate, traffic)
        for check in traffic_result.checks:
            if not check.ok:
                reasons.append(describe_traffic(check))
        if verdict == "PASS" and not traffic_result.verified:
            verdict = "WARN"

    note_sides: Dict[str, List[str]] = {}
    for side, parsed in (("baseline", baseline), ("candidate", candidate)):
        for note in parsed.notes:
            note_sides.setdefault(note, []).append(side)
    for note, sides in note_sides.items():
        scope = "both files" if len(sides) == 2 else f"{sides[0]} file"
        reasons.append(f"parse note ({scope}): {note}")

    return GateResult(
        verdict=verdict,
        baseline_file=baseline.source_file,
        candidate_file=candidate.source_file,
        checks=checks,
        reasons=reasons,
        baseline_layout=baseline.layout,
        candidate_layout=candidate.layout,
        readback=readback,
        traffic=traffic_result,
    )
