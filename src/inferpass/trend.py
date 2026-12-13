"""Slow-drift detection across stored baselines.

The gate compares two runs. That misses the most common real failure mode: a
service that gets 3% slower every release. Each step passes the gate, and after
five releases the budget is gone.

`trend` answers the question the gate cannot: has this configuration been
drifting in one direction, even though no single step was large enough to block?

This is the reason the baseline store exists. A single comparison needs one file;
this needs the history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .bench import BenchResult

TREND_METRICS = [
    # (key, label, direction, default threshold %)
    ("ttft_p95_ms", "TTFT p95 (ms)", "lower_better", 10.0),
    ("tpot_p95_ms", "TPOT p95 (ms)", "lower_better", 10.0),
    ("output_throughput", "Output throughput (tok/s)", "higher_better", 5.0),
    ("cost_per_million_output_tokens", "$/1M output tokens", "lower_better", 10.0),
]

VERDICTS = ("insufficient", "stable", "improving", "creep")


@dataclass
class Point:
    index: int
    label: str
    value: float

    def to_dict(self) -> Dict[str, Any]:
        return {"index": self.index, "label": self.label, "value": round(self.value, 3)}


@dataclass
class MetricTrend:
    metric: str
    label: str
    direction: str
    points: List[Point]
    first: Optional[float] = None
    last: Optional[float] = None
    cumulative_pct: Optional[float] = None
    run_length: int = 0
    run_pct: Optional[float] = None
    verdict: str = "insufficient"

    def to_dict(self) -> Dict[str, Any]:
        def r(v):
            return None if v is None else round(v, 2)

        return {
            "metric": self.metric,
            "label": self.label,
            "direction": self.direction,
            "points": [p.to_dict() for p in self.points],
            "first": r(self.first),
            "last": r(self.last),
            "cumulative_pct": r(self.cumulative_pct),
            "run_length": self.run_length,
            "run_pct": r(self.run_pct),
            "verdict": self.verdict,
        }


def _value(result: BenchResult, metric: str) -> Optional[float]:
    if metric == "cost_per_million_output_tokens":
        raw = result.extra.get(metric)
    else:
        raw = result.metrics().get(metric)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    return float(raw)


def _worse(prev: float, cur: float, direction: str) -> bool:
    return cur > prev if direction == "lower_better" else cur < prev


def _pct(prev: float, cur: float) -> float:
    if prev == 0:
        return 0.0
    return (cur - prev) / prev * 100.0


def _analyze_metric(
    records: List[BenchResult],
    metric: str,
    label: str,
    direction: str,
    threshold: float,
    min_run: int,
) -> MetricTrend:
    points: List[Point] = []
    for index, result in enumerate(records):
        value = _value(result, metric)
        if value is None:
            continue
        points.append(
            Point(index=index, label=result.source_file or f"run {index + 1}", value=value)
        )

    trend = MetricTrend(metric=metric, label=label, direction=direction, points=points)
    if len(points) < 2:
        return trend

    values = [p.value for p in points]
    trend.first = values[0]
    trend.last = values[-1]
    trend.cumulative_pct = _pct(values[0], values[-1])

    # Count consecutive worsening steps from the most recent run backwards.
    run = 0
    for i in range(len(values) - 1, 0, -1):
        if _worse(values[i - 1], values[i], direction):
            run += 1
        else:
            break
    trend.run_length = run
    if run > 0:
        start = len(values) - 1 - run
        trend.run_pct = _pct(values[start], values[-1])
    else:
        trend.run_pct = 0.0

    if len(points) < min_run:
        trend.verdict = "insufficient"
    elif run >= min_run and abs(trend.run_pct or 0.0) > threshold:
        # Each step was small; together they are not.
        trend.verdict = "creep"
    elif trend.cumulative_pct is not None and abs(trend.cumulative_pct) > threshold:
        improved = (
            trend.cumulative_pct < 0
            if direction == "lower_better"
            else trend.cumulative_pct > 0
        )
        trend.verdict = "improving" if improved else "stable"
    else:
        trend.verdict = "stable"
    return trend


def analyze(
    records: List[BenchResult],
    threshold: Optional[float] = None,
    min_run: int = 3,
) -> List[MetricTrend]:
    """`records` must be in chronological order (oldest first).

    `threshold=None` keeps each metric's own budget (10% for latency and cost,
    5% for throughput). A number overrides all of them, which is useful when a
    team has a single contractual number.
    """
    return [
        _analyze_metric(
            records,
            key,
            label,
            direction,
            threshold if threshold is not None else default,
            min_run,
        )
        for key, label, direction, default in TREND_METRICS
    ]


def summarize(trends: List[MetricTrend]) -> Dict[str, Any]:
    creep = [t for t in trends if t.verdict == "creep"]
    return {
        "verdict": "CREEP" if creep else "STABLE",
        "creeping": [t.metric for t in creep],
        "metrics": [t.to_dict() for t in trends],
    }
