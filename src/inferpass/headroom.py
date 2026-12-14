"""How much room is left right now.

`plan` answers "how much fits on this box" from assumptions. `headroom` answers
"how much is left" from what the service is actually doing: the KV occupancy and
the queue depth are the two numbers that move before latency does, which is why
they are the right early-warning signal and why a latency p95 is not.

The estimate is deliberately crude and stated as such: it assumes the average
sequence length stays where it is. When that assumption is wrong, the report
says so by disagreeing with the plan loudly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import metrics
from .estimator import Estimate
from .schema import Plan

KV_METRICS = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"

VERDICTS = ("ok", "tight", "saturated", "unknown")


@dataclass
class Headroom:
    source_plan: str
    source_metrics: Optional[str] = None
    max_concurrency: Optional[int] = None
    kv_pool_gb: Optional[float] = None
    watermark: float = 0.95
    kv_usage: Optional[float] = None
    running: Optional[float] = None
    waiting: Optional[float] = None
    slots: Optional[float] = None
    headroom_pct: Optional[float] = None
    verdict: str = "unknown"
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        def r(value, digits=2):
            return None if value is None else round(value, digits)

        return {
            "verdict": self.verdict,
            "exit_code": 1 if self.verdict == "saturated" else 0,
            "plan": self.source_plan,
            "metrics": self.source_metrics,
            "capacity": {
                "max_concurrency": self.max_concurrency,
                "kv_pool_gb": r(self.kv_pool_gb),
                "watermark": r(self.watermark, 3),
            },
            "now": {
                "running": r(self.running, 0),
                "waiting": r(self.waiting, 0),
                "kv_usage": r(self.kv_usage, 3),
            },
            "headroom": {"slots": r(self.slots, 1), "percent": r(self.headroom_pct, 1)},
            "notes": self.notes,
        }


def compute(
    plan: Plan,
    estimate_result: Estimate,
    samples: Optional[List[metrics.Sample]] = None,
    source_metrics: Optional[str] = None,
    tight_below_pct: float = 25.0,
) -> Headroom:
    result = Headroom(
        source_plan=plan.source,
        source_metrics=source_metrics,
        max_concurrency=estimate_result.max_concurrency,
        kv_pool_gb=estimate_result.kv_pool_gb_per_gpu,
        watermark=plan.options.kv_watermark,
    )

    if samples is None:
        result.verdict = "unknown"
        result.notes.append(
            "No snapshot given, so this is the plan's capacity, not the service's "
            "headroom. Pass --metrics to answer 'how much is left right now'."
        )
        return result

    usage = None
    for name in KV_METRICS:
        usage = metrics.gauge(samples, name)
        if usage is not None:
            break
    result.kv_usage = usage
    result.running = metrics.gauge(samples, RUNNING)
    result.waiting = metrics.gauge(samples, WAITING)

    if usage is None:
        result.verdict = "unknown"
        result.notes.append(
            "No KV-cache gauge in the snapshot; headroom needs `vllm:kv_cache_usage_perc`."
        )
        return result
    if result.running is None:
        result.verdict = "unknown"
        result.notes.append("No running-request gauge; cannot relate KV to concurrency.")
        return result
    if usage <= 0 or result.running <= 0:
        result.verdict = "unknown"
        result.notes.append(
            "The service is idle: 0 requests means the KV ratio carries no "
            "information about per-request footprint, and idle is not evidence of "
            "capacity. Re-run under load."
        )
        return result

    # Remaining requests at the current average footprint.
    result.slots = result.running * (result.watermark - usage) / usage
    result.headroom_pct = result.slots / result.running * 100.0

    queueing = bool(result.waiting and result.waiting > 0)
    if usage >= result.watermark or queueing:
        result.verdict = "saturated"
        if queueing:
            result.notes.append(
                f"{result.waiting:.0f} request(s) waiting: the engine is already "
                "queueing, which happens before p95 breaks."
            )
        else:
            result.notes.append(
                "KV cache is at or above the watermark; the next requests will "
                "preempt or queue."
            )
    elif result.headroom_pct < tight_below_pct:
        result.verdict = "tight"
    else:
        result.verdict = "ok"

    if result.max_concurrency:
        ratio = result.running / result.max_concurrency
        if ratio < 0.25 or ratio > 2.0:
            result.notes.append(
                f"Running {result.running:.0f} against a planned max of "
                f"{result.max_concurrency}: the observed footprint differs from the "
                "plan's assumption by more than 4x. Re-check the workload section "
                "(input/output tokens) before trusting either number."
            )
    return result


def exit_code(result: Headroom, fail_on_tight: bool = False) -> int:
    if result.verdict == "saturated":
        return 1
    if fail_on_tight and result.verdict == "tight":
        return 1
    return 0


def saturation_eta(result: Headroom, growth_pct_per_hour: float) -> Optional[float]:
    """Hours until the KV watermark, at a given linear growth rate.

    Kept here rather than in the report because it is arithmetic with an
    assumption attached, and the assumption deserves a name.
    """
    if (
        growth_pct_per_hour <= 0
        or result.kv_usage is None
        or result.kv_usage <= 0
        or result.kv_usage >= result.watermark
    ):
        return None
    remaining = result.watermark - result.kv_usage
    per_hour = result.kv_usage * growth_pct_per_hour / 100.0
    if per_hour <= 0:
        return None
    hours = remaining / per_hour
    return None if math.isinf(hours) else hours
