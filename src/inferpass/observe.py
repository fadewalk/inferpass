"""Post-change verification: what the plan promised vs what the service did.

The gate is a prediction made before deploy. This module is the other half:
read one `/metrics` snapshot from the running service, compute the same SLO
metrics, and report the deviation. A plan that promised 363 ms TTFT and a
service sitting at 402 ms is not a gate failure — it is a calibration failure,
and it is invisible to every dashboard.

Prometheus names are hard-coded because they are a contract with vLLM, not a
config surface. If vLLM renames a metric, the field becomes `None` and says so;
it never guesses.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from . import metrics
from .estimator import estimate
from .schema import ConfigError, plan_from_dict

TTFT = "vllm:time_to_first_token_seconds"
TPOT = "vllm:request_time_per_output_token_seconds"
E2E = "vllm:e2e_request_latency_seconds"
GENERATION_TOKENS = "vllm:generation_tokens_total"
PROMPT_TOKENS = "vllm:prompt_tokens_total"
SUCCESS = "vllm:request_success_total"
RUNNING = "vllm:num_requests_running"
WAITING = "vllm:num_requests_waiting"
KV_USAGE = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")

DIRECTIONS = {
    "ttft_p95_ms": "lower_better",
    "tpot_p95_ms": "lower_better",
    "usd_per_million_output_tokens": "lower_better",
}


def _round(value, digits: int = 2):
    return None if value is None else round(value, digits)


@dataclass
class Observation:
    source: str
    ttft_p95_ms: Optional[float] = None
    tpot_p95_ms: Optional[float] = None
    e2e_p95_ms: Optional[float] = None
    requests_finished: Optional[float] = None
    output_tokens: Optional[float] = None
    prompt_tokens: Optional[float] = None
    output_tokens_per_s: Optional[float] = None
    requests_per_s: Optional[float] = None
    usd_per_million_output_tokens: Optional[float] = None
    ttft_slo_ratio: Optional[float] = None
    tpot_slo_ratio: Optional[float] = None
    slo_ratio_lower: Optional[float] = None
    slo_ratio_upper: Optional[float] = None
    kv_cache_usage: Optional[float] = None
    running: Optional[float] = None
    waiting: Optional[float] = None
    window_s: Optional[float] = None
    window_kind: str = "none"  # none | lifetime | interval
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        def r(value, digits=2):
            return None if value is None else round(value, digits)

        return {
            "source": self.source,
            "window_kind": self.window_kind,
            "window_s": self.window_s,
            "latency": {
                "ttft_p95_ms": r(self.ttft_p95_ms),
                "tpot_p95_ms": r(self.tpot_p95_ms),
                "e2e_p95_ms": r(self.e2e_p95_ms),
            },
            "slo": {
                "ttft_ratio": r(self.ttft_slo_ratio, 4),
                "tpot_ratio": r(self.tpot_slo_ratio, 4),
                "both_lower": r(self.slo_ratio_lower, 4),
                "both_upper": r(self.slo_ratio_upper, 4),
            },
            "throughput": {
                "output_tokens_per_s": r(self.output_tokens_per_s, 1),
                "requests_per_s": r(self.requests_per_s, 3),
                "requests_finished": r(self.requests_finished, 0),
                "output_tokens": r(self.output_tokens, 0),
                "prompt_tokens": r(self.prompt_tokens, 0),
            },
            "cost": {"usd_per_million_output_tokens": r(self.usd_per_million_output_tokens, 4)},
            "state": {
                "running": r(self.running, 0),
                "waiting": r(self.waiting, 0),
                "kv_cache_usage": r(self.kv_cache_usage, 3),
            },
            "notes": self.notes,
        }


@dataclass
class Expectation:
    source: str
    kind: str  # plan | bench
    ttft_p95_ms: Optional[float] = None
    tpot_p95_ms: Optional[float] = None
    usd_per_million_output_tokens: Optional[float] = None
    hourly_cost_usd: Optional[float] = None
    ttft_slo_ms: Optional[float] = None
    tpot_slo_ms: Optional[float] = None
    attainment: Optional[float] = None
    output_throughput: Optional[float] = None


@dataclass
class Check:
    metric: str
    label: str
    expected: Optional[float]
    observed: Optional[float]
    delta_pct: Optional[float]
    verdict: str  # MATCH | WORSE | BETTER | UNKNOWN

    def to_dict(self) -> Dict[str, Any]:
        def r(value, digits=2):
            return None if value is None else round(value, digits)

        return {
            "metric": self.metric,
            "expected": r(self.expected),
            "observed": r(self.observed),
            "delta_pct": r(self.delta_pct, 1),
            "verdict": self.verdict,
        }


@dataclass
class ObserveResult:
    observation: Observation
    expectation: Expectation
    checks: List[Check]
    tolerance_pct: float

    @property
    def verdict(self) -> str:
        verdicts = [c.verdict for c in self.checks]
        if "WORSE" in verdicts:
            return "WORSE"
        if "MATCH" in verdicts or "BETTER" in verdicts:
            return "MATCH"
        return "UNKNOWN"

    @property
    def exit_code(self) -> int:
        return 1 if self.verdict == "WORSE" else 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "exit_code": self.exit_code,
            "tolerance_pct": self.tolerance_pct,
            "expectation": {
                "source": self.expectation.source,
                "kind": self.expectation.kind,
                "ttft_p95_ms": _round(self.expectation.ttft_p95_ms),
                "tpot_p95_ms": _round(self.expectation.tpot_p95_ms),
                "usd_per_million_output_tokens": _round(
                    self.expectation.usd_per_million_output_tokens, 4
                ),
            },
            "checks": [c.to_dict() for c in self.checks],
            "observation": self.observation.to_dict(),
        }


def read(path: str) -> List[metrics.Sample]:
    file = Path(path)
    if not file.exists():
        raise FileNotFoundError(str(file))
    return metrics.parse(file.read_text(encoding="utf-8"))


def _p95(samples: List[metrics.Sample], name: str) -> Optional[float]:
    return metrics.quantile(metrics.buckets(samples, name), 0.95)


def observe(
    samples: List[metrics.Sample],
    source: str,
    previous: Optional[List[metrics.Sample]] = None,
    window_s: Optional[float] = None,
    ttft_slo_ms: Optional[float] = None,
    tpot_slo_ms: Optional[float] = None,
    hourly_cost_usd: Optional[float] = None,
) -> Observation:
    """`window_s` is the measurement window: explicitly given for two snapshots,
    or the process uptime for a single one. Without it, only distributions are
    reported — a single scrape of a counter cannot yield a rate."""
    obs = Observation(source=source)

    ttft = _p95(samples, TTFT)
    obs.ttft_p95_ms = None if ttft is None else ttft * 1000.0
    tpot = _p95(samples, TPOT)
    obs.tpot_p95_ms = None if tpot is None else tpot * 1000.0
    e2e = _p95(samples, E2E)
    obs.e2e_p95_ms = None if e2e is None else e2e * 1000.0

    obs.requests_finished = metrics.total(samples, SUCCESS)
    obs.output_tokens = metrics.total(samples, GENERATION_TOKENS)
    obs.prompt_tokens = metrics.total(samples, PROMPT_TOKENS)
    obs.running = metrics.gauge(samples, RUNNING)
    obs.waiting = metrics.gauge(samples, WAITING)
    for name in KV_USAGE:
        value = metrics.gauge(samples, name)
        if value is not None:
            obs.kv_cache_usage = value
            break

    if ttft is None:
        obs.notes.append(f"`{TTFT}` not found; TTFT is unknown, not zero.")
    if tpot is None:
        obs.notes.append(f"`{TPOT}` not found; TPOT is unknown, not zero.")

    # SLO attainment, per constraint and for both together.
    if ttft_slo_ms is not None and ttft is not None:
        obs.ttft_slo_ratio = metrics.ratio_below(
            metrics.buckets(samples, TTFT), ttft_slo_ms / 1000.0
        )
    if tpot_slo_ms is not None and tpot is not None:
        obs.tpot_slo_ratio = metrics.ratio_below(
            metrics.buckets(samples, TPOT), tpot_slo_ms / 1000.0
        )
    if obs.ttft_slo_ratio is not None and obs.tpot_slo_ratio is not None:
        low = obs.ttft_slo_ratio + obs.tpot_slo_ratio - 1.0
        obs.slo_ratio_lower = max(0.0, low)
        obs.slo_ratio_upper = min(obs.ttft_slo_ratio, obs.tpot_slo_ratio)
        obs.notes.append(
            "Per-constraint histograms cannot give the exact joint attainment. "
            "`both_lower`/`both_upper` are the Frechet bounds; the truth is between them."
        )

    if window_s is not None and window_s > 0:
        obs.window_s = window_s
        obs.window_kind = "interval" if previous is not None else "lifetime"
        before_tokens = 0.0
        before_requests = 0.0
        if previous is not None:
            before_tokens = metrics.total(previous, GENERATION_TOKENS) or 0.0
            before_requests = metrics.total(previous, SUCCESS) or 0.0
        if obs.output_tokens is not None:
            delta_tokens = obs.output_tokens - before_tokens
            if delta_tokens < 0:
                obs.notes.append(
                    "Generation-token counter went backwards; the service restarted "
                    "between snapshots, so throughput and cost are not computed."
                )
            else:
                obs.output_tokens_per_s = delta_tokens / window_s
        if obs.requests_finished is not None:
            delta_requests = obs.requests_finished - before_requests
            if delta_requests < 0:
                obs.notes.append("Request counter went backwards; rate is not computed.")
            else:
                obs.requests_per_s = delta_requests / window_s
        if (
            hourly_cost_usd is not None
            and obs.output_tokens_per_s is not None
            and obs.output_tokens_per_s > 0
        ):
            spent = hourly_cost_usd * (window_s / 3600.0)
            produced = obs.output_tokens_per_s * window_s
            obs.usd_per_million_output_tokens = spent / produced * 1e6
    else:
        obs.notes.append(
            "No window given (use --window-seconds for two snapshots, or "
            "--uptime-seconds for one): throughput and cost are not computed."
        )
    return obs


def load_expectation(path: str) -> Expectation:
    """Accept a plan YAML, `inferpass plan --json` output, or a bench JSON.

    A plan YAML is the only one that carries the declared SLO, which is why it
    is the recommended input.
    """
    file = Path(path)
    if not file.exists():
        raise FileNotFoundError(str(file))
    text = file.read_text(encoding="utf-8")

    if path.endswith((".yaml", ".yml")):
        raw = yaml.safe_load(text)
        if not isinstance(raw, dict):
            raise ConfigError(f"{path} is not a plan document")
        plan = plan_from_dict(raw, source=path)
        est = estimate(plan)
        return Expectation(
            source=path,
            kind="plan",
            ttft_p95_ms=est.ttft_ms,
            tpot_p95_ms=est.tpot_ms,
            usd_per_million_output_tokens=est.cost_per_million_output_tokens,
            hourly_cost_usd=est.hourly_cost_usd,
            ttft_slo_ms=plan.slo.ttft_ms,
            tpot_slo_ms=plan.slo.tpot_ms,
            attainment=plan.slo.attainment,
            output_throughput=est.goodput_output_tokens_s,
        )

    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ConfigError(f"{path} is not a plan or bench document")

    if "latency" in payload and "cost" in payload:
        latency = payload.get("latency") or {}
        cost = payload.get("cost") or {}
        capacity = payload.get("capacity") or {}
        return Expectation(
            source=path,
            kind="plan",
            ttft_p95_ms=latency.get("ttft_ms"),
            tpot_p95_ms=latency.get("tpot_ms"),
            usd_per_million_output_tokens=cost.get("usd_per_million_output_tokens"),
            hourly_cost_usd=cost.get("hourly_cost_usd"),
            output_throughput=capacity.get("goodput_output_tokens_s"),
        )

    if "ttft_p95_ms" in payload or "tpot_p95_ms" in payload:
        extra = payload.get("extra") or {}
        return Expectation(
            source=path,
            kind="bench",
            ttft_p95_ms=payload.get("ttft_p95_ms"),
            tpot_p95_ms=payload.get("tpot_p95_ms"),
            usd_per_million_output_tokens=extra.get("cost_per_million_output_tokens"),
            output_throughput=payload.get("output_throughput"),
        )

    raise ConfigError(
        f"{path}: not a plan YAML, not `inferpass plan --json` output, not a bench JSON"
    )


def _judge(expected, observed, direction: str, tolerance: float):
    if expected is None or observed is None:
        return None, "UNKNOWN"
    if expected == 0:
        return None, "UNKNOWN"
    delta = (observed - expected) / expected * 100.0
    if abs(delta) <= tolerance:
        return delta, "MATCH"
    worse = delta > 0 if direction == "lower_better" else delta < 0
    return delta, "WORSE" if worse else "BETTER"


def compare(
    observation: Observation,
    expectation: Expectation,
    tolerance_pct: float = 10.0,
) -> ObserveResult:
    pairs = [
        ("ttft_p95_ms", "TTFT p95 (ms)"),
        ("tpot_p95_ms", "TPOT p95 (ms)"),
        ("usd_per_million_output_tokens", "$/1M output tokens"),
    ]
    checks: List[Check] = []
    for metric, label in pairs:
        delta, verdict = _judge(
            getattr(expectation, metric),
            getattr(observation, metric),
            DIRECTIONS[metric],
            tolerance_pct,
        )
        checks.append(
            Check(
                metric=metric,
                label=label,
                expected=getattr(expectation, metric),
                observed=getattr(observation, metric),
                delta_pct=delta,
                verdict=verdict,
            )
        )
    return ObserveResult(
        observation=observation,
        expectation=expectation,
        checks=checks,
        tolerance_pct=tolerance_pct,
    )
