"""Workload representativeness: was the benchmark shaped like production?

A gate answers "did this change make latency or cost worse on this benchmark?".
It does not, by itself, answer "is this benchmark anything like the traffic we
serve?". Those are different questions, and the gap between them is easy to
miss: a run at 1,024 prompt tokens says little about TTFT for production
requests whose median prompt is 4,096, because prefill cost grows faster than
linearly with context length.

This module reads production prompt and generation length histograms from a
Prometheus `/metrics` snapshot (`vllm:request_prompt_tokens` and
`vllm:request_generation_tokens`) and compares their p50 with the benchmark's
mean prompt and output length. A shape that is more than `factor` times off is
not an error in the benchmark — it is a different workload — so it caps the
verdict at WARN, never FAIL. A missing side (the snapshot has no histogram, or
the benchmark file reports no token counts) is reported as unmeasured for the
same reason readback does it: an unchecked claim is not a passing one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import metrics
from .bench import BenchResult

PROMPT_HIST = "vllm:request_prompt_tokens"
OUTPUT_HIST = "vllm:request_generation_tokens"

MATCHED = "matched"
SHORTER = "shorter"
LONGER = "longer"
UNMEASURED = "unmeasured"

# How far the benchmark's mean may sit from the production p50 before the shape
# counts as a different workload. A factor of 2 is wide on purpose: the gate
# flags "you benchmarked a different workload", not "the numbers differ by 10%".
DEFAULT_FACTOR = 2.0


def _round(value: Optional[float], digits: int = 1) -> Optional[float]:
    return None if value is None else round(value, digits)


@dataclass
class TrafficShape:
    """Production prompt/output token lengths read from a /metrics snapshot."""

    source_file: str
    prompt_p50: Optional[float] = None
    prompt_p95: Optional[float] = None
    output_p50: Optional[float] = None
    output_p95: Optional[float] = None
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file": self.source_file,
            "prompt_tokens": {"p50": _round(self.prompt_p50), "p95": _round(self.prompt_p95)},
            "output_tokens": {"p50": _round(self.output_p50), "p95": _round(self.output_p95)},
            "notes": self.notes,
        }


@dataclass
class ShapeCheck:
    key: str  # "prompt" | "output"
    benchmark_mean: Optional[float]
    production_p50: Optional[float]
    production_p95: Optional[float]
    ratio: Optional[float]  # benchmark_mean / production_p50
    status: str  # matched | shorter | longer | unmeasured
    missing: str = ""

    @property
    def ok(self) -> bool:
        return self.status == MATCHED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "benchmark_mean": _round(self.benchmark_mean),
            "production_p50": _round(self.production_p50),
            "production_p95": _round(self.production_p95),
            "ratio": None if self.ratio is None else round(self.ratio, 3),
            "status": self.status,
            "missing": self.missing or None,
        }


@dataclass
class TrafficComparison:
    source_file: str
    checks: List[ShapeCheck] = field(default_factory=list)
    factor: float = DEFAULT_FACTOR

    @property
    def verified(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file": self.source_file,
            "verified": self.verified,
            "factor": self.factor,
            "checks": [c.to_dict() for c in self.checks],
        }


def parse(path: str) -> TrafficShape:
    """Read the two length histograms from a Prometheus text snapshot.

    A missing histogram is a note, not an exception: the caller decides what an
    unchecked shape means for the verdict.
    """
    text = Path(path).read_text(encoding="utf-8")
    samples = metrics.parse(text)
    shape = TrafficShape(source_file=path)
    for key, name in (("prompt", PROMPT_HIST), ("output", OUTPUT_HIST)):
        table = metrics.buckets(samples, name)
        if not table:
            shape.notes.append(f"{name} histogram not found in {path}")
            continue
        series = {
            tuple(sorted((k, v) for k, v in s.labels.items() if k != "le"))
            for s in samples
            if s.name == name + "_bucket"
        }
        if len(series) > 1:
            shape.notes.append(
                f"{name} has {len(series)} series; buckets were summed across them — "
                "take the snapshot from a single model for an exact comparison"
            )
        setattr(shape, f"{key}_p50", metrics.quantile(table, 0.5))
        setattr(shape, f"{key}_p95", metrics.quantile(table, 0.95))
    return shape


def compare(
    benchmark: BenchResult,
    shape: TrafficShape,
    factor: float = DEFAULT_FACTOR,
) -> TrafficComparison:
    """Compare the candidate benchmark's mean lengths with production's p50."""
    if factor <= 1.0:
        raise ValueError("traffic factor must be > 1")
    checks: List[ShapeCheck] = []
    for key, extra_key, p50, p95, hist in (
        ("prompt", "prompt_tokens_mean", shape.prompt_p50, shape.prompt_p95, PROMPT_HIST),
        ("output", "output_tokens_mean", shape.output_p50, shape.output_p95, OUTPUT_HIST),
    ):
        raw_mean = benchmark.extra.get(extra_key)
        mean = (
            float(raw_mean)
            if isinstance(raw_mean, (int, float)) and not isinstance(raw_mean, bool)
            else None
        )
        if mean is None or mean <= 0:
            checks.append(
                ShapeCheck(
                    key=key,
                    benchmark_mean=None,
                    production_p50=p50,
                    production_p95=p95,
                    ratio=None,
                    status=UNMEASURED,
                    missing="the benchmark file does not report per-request token counts",
                )
            )
            continue
        if p50 is None or p50 <= 0:
            checks.append(
                ShapeCheck(
                    key=key,
                    benchmark_mean=mean,
                    production_p50=None,
                    production_p95=p95,
                    ratio=None,
                    status=UNMEASURED,
                    missing=f"the snapshot has no {hist} histogram",
                )
            )
            continue
        ratio = mean / p50
        if ratio < 1.0 / factor:
            status = SHORTER
        elif ratio > factor:
            status = LONGER
        else:
            status = MATCHED
        checks.append(
            ShapeCheck(
                key=key,
                benchmark_mean=mean,
                production_p50=p50,
                production_p95=p95,
                ratio=ratio,
                status=status,
            )
        )
    return TrafficComparison(source_file=shape.source_file, checks=checks, factor=factor)


def describe(check: ShapeCheck) -> str:
    """One reason sentence for a check that is not matched."""
    if check.status == UNMEASURED:
        label = "prompts" if check.key == "prompt" else "outputs"
        return f"traffic shape could not check {label}: {check.missing}"
    assert check.benchmark_mean is not None and check.production_p50 is not None
    assert check.ratio is not None
    if check.key == "prompt":
        noun, consequence = "prompts", (
            "prefill is superlinear in context length, so this run does not "
            "exercise production-like TTFT"
        )
    else:
        noun, consequence = "outputs", (
            "decode time scales with output length, so production TPOT is "
            "tested at a different generation length"
        )
    if check.status == SHORTER:
        span = f"{1.0 / check.ratio:.1f}× shorter"
    else:
        span = f"{check.ratio:.1f}× longer"
    return (
        f"traffic shape: benchmark {noun} average {check.benchmark_mean:,.0f} tokens "
        f"vs production p50 {check.production_p50:,.0f} ({span}) — {consequence}"
    )