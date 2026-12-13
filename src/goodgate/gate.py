"""The gate: compare a candidate run against a baseline and return a verdict.

Two things make this more than a diff:

1. Direction-aware thresholds (latency may not grow, throughput may not shrink).
2. Bootstrap confidence intervals on the delta when raw samples are available,
   so a 6% "regression" measured with huge variance is reported as noisy
   instead of blocking a release.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .bench import BenchResult

METRICS = [
    # (key, label, direction, default threshold %)
    ("ttft_p95_ms", "TTFT p95 (ms)", "lower_better", 10.0),
    ("tpot_p95_ms", "TPOT p95 (ms)", "lower_better", 10.0),
    ("output_throughput", "Output throughput (tok/s)", "higher_better", 5.0),
    ("request_throughput", "Request throughput (req/s)", "higher_better", 5.0),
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

    @property
    def exit_code(self) -> int:
        return 1 if self.verdict == "FAIL" else 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            "baseline": self.baseline_file,
            "candidate": self.candidate_file,
            "checks": [c.to_dict() for c in self.checks],
            "reasons": self.reasons,
        }


def _metric_value(result: BenchResult, key: str) -> Optional[float]:
    if key == "cost_per_million_output_tokens":
        value = result.extra.get("cost_per_million_output_tokens")
        return float(value) if isinstance(value, (int, float)) else None
    value = result.metrics().get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _raw_for(result: BenchResult, metric: str) -> List[float]:
    if metric.startswith("ttft"):
        return result.raw_ttft_ms
    if metric.startswith("tpot"):
        return result.raw_tpot_ms
    return []


def _bootstrap_delta_ci(
    base: List[float], cand: List[float], iterations: int = 1000, seed: int = 7
) -> Optional[tuple]:
    if len(base) < 20 or len(cand) < 20:
        return None
    rng = random.Random(seed)
    deltas: List[float] = []
    for _ in range(iterations):
        b = statistics.mean(rng.choices(base, k=len(base)))
        c = statistics.mean(rng.choices(cand, k=len(cand)))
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
    magnitude = abs(delta_pct)
    regressed = (
        delta_pct > 0 if direction == "lower_better" else delta_pct < 0
    )
    if not regressed or magnitude <= threshold:
        return "ok"
    # A regression beyond 2x the threshold is treated as a hard failure.
    hard = magnitude > threshold * 2.0
    if ci is not None:
        # Confidence interval must agree that the regression is real.
        clear = ci[0] > 0 if direction == "lower_better" else ci[1] < 0
        if not clear:
            return "warn"
    return "fail" if hard else "warn"


def compare(
    baseline: BenchResult,
    candidate: BenchResult,
    latency_threshold_pct: float = 10.0,
    throughput_threshold_pct: float = 5.0,
) -> GateResult:
    checks: List[Check] = []
    reasons: List[str] = []

    for key, label, direction, default_threshold in METRICS:
        if key.endswith("_ms"):
            threshold = latency_threshold_pct
        elif "throughput" in key:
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
    elif all(c.severity == "missing" for c in checks):
        verdict = "WARN"
        reasons.append("no comparable metrics found in the supplied files")
    else:
        verdict = "PASS"

    return GateResult(
        verdict=verdict,
        baseline_file=baseline.source_file,
        candidate_file=candidate.source_file,
        checks=checks,
        reasons=reasons,
    )
