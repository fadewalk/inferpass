"""Parsers for benchmark output produced by vLLM, GuideLLM and AIPerf.

We deliberately do not re-implement benchmarking. InferPass reads the JSON that
existing tools already emit, normalizes it into one shape, and judges it. That
keeps the tool honest: it is a gate, not another load generator.

Normalizing is where a gate goes quietly wrong, so three rules apply here:

1. **Layout first, guessing second.** Each supported tool has documented field
   names; when one of those markers is present the parser reads exactly those
   fields. Only an unrecognized file falls back to matching by name, and that
   fallback says so in `BenchResult.notes` instead of passing as equal.

2. **Units come from the data.** vLLM reports milliseconds in `_ms` fields,
   AIPerf states a `unit` in every metric block, and GuideLLM mixes
   millisecond fields with `request_latency` in seconds. A value is only
   trusted once it is in milliseconds; anything else is converted or refused.

3. **Nothing is invented.** A percentile that the source did not report is
   interpolated only when both neighbours exist, and the result is labelled.
   TPOT is never taken from inter-token latency: they measure different
   intervals, and substituting one for the other hides a real difference.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

VLLM = "vllm"
AIPERF = "aiperf"
GUIDELLM = "guidellm"
GENERIC = "generic"

# Multipliers into milliseconds. A unit that is not here is not guessed at.
UNIT_SCALES: Dict[str, float] = {
    "ms": 1.0,
    "msec": 1.0,
    "millisecond": 1.0,
    "milliseconds": 1.0,
    "s": 1000.0,
    "sec": 1000.0,
    "secs": 1000.0,
    "second": 1000.0,
    "seconds": 1000.0,
    "us": 0.001,
    "usec": 0.001,
    "microsecond": 0.001,
    "microseconds": 0.001,
    "ns": 0.000001,
    "nanosecond": 0.000001,
    "nanoseconds": 0.000001,
}


@dataclass
class BenchResult:
    source_file: str
    model: Optional[str] = None
    num_requests: Optional[int] = None
    duration_s: Optional[float] = None
    ttft_mean_ms: Optional[float] = None
    ttft_p95_ms: Optional[float] = None
    ttft_p99_ms: Optional[float] = None
    tpot_mean_ms: Optional[float] = None
    tpot_p95_ms: Optional[float] = None
    tpot_p99_ms: Optional[float] = None
    request_throughput: Optional[float] = None
    output_throughput: Optional[float] = None
    total_token_throughput: Optional[float] = None
    raw_ttft_ms: List[float] = field(default_factory=list)
    raw_tpot_ms: List[float] = field(default_factory=list)
    layout: str = GENERIC
    notes: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_file": self.source_file,
            "model": self.model,
            "num_requests": self.num_requests,
            "duration_s": self.duration_s,
            "ttft_mean_ms": self.ttft_mean_ms,
            "ttft_p95_ms": self.ttft_p95_ms,
            "ttft_p99_ms": self.ttft_p99_ms,
            "tpot_mean_ms": self.tpot_mean_ms,
            "tpot_p95_ms": self.tpot_p95_ms,
            "tpot_p99_ms": self.tpot_p99_ms,
            "request_throughput": self.request_throughput,
            "output_throughput": self.output_throughput,
            "total_token_throughput": self.total_token_throughput,
            "layout": self.layout,
            "notes": self.notes,
            "extra": self.extra,
            "raw_samples": {
                "ttft": len(self.raw_ttft_ms),
                "tpot": len(self.raw_tpot_ms),
            },
        }

    def metrics(self) -> Dict[str, Optional[float]]:
        return {
            "ttft_mean_ms": self.ttft_mean_ms,
            "ttft_p95_ms": self.ttft_p95_ms,
            "ttft_p99_ms": self.ttft_p99_ms,
            "tpot_mean_ms": self.tpot_mean_ms,
            "tpot_p95_ms": self.tpot_p95_ms,
            "tpot_p99_ms": self.tpot_p99_ms,
            "request_throughput": self.request_throughput,
            "output_throughput": self.output_throughput,
            "total_token_throughput": self.total_token_throughput,
        }


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _scale_for(unit: Any) -> Optional[float]:
    """Multiplier into ms for a declared unit, or None if we do not know it."""
    if not isinstance(unit, str):
        return None
    return UNIT_SCALES.get(unit.strip().lower())


def _in_ms(value: Any, unit: Optional[str], notes: List[str], label: str) -> Optional[float]:
    """Convert one number to milliseconds using its declared unit.

    A missing or unknown unit is not assumed to be milliseconds. The value is
    dropped and the reason recorded, because a silently wrong unit is the one
    error a gate cannot afford: 800 ms and 0.8 s both pass a 1000 ms threshold
    and mean different things.
    """
    num = _number(value)
    if num is None:
        return None
    if unit is None:
        notes.append(f"{label}: no unit declared, value dropped rather than assumed to be ms")
        return None
    scale = _scale_for(unit)
    if scale is None:
        notes.append(f"{label}: unit {unit!r} not recognized, value dropped")
        return None
    if scale != 1.0:
        return num * scale
    return num


def _stat_from_distribution(node: Dict[str, Any], stat: str) -> Any:
    """Read mean/p95/p99 out of a stats block, using documented key spellings."""
    keys = {
        "mean": ("mean", "avg", "average"),
        "p50": ("p50", "median", "med"),
        "p95": ("p95", "pct95", "95th"),
        "p99": ("p99", "pct99", "99th"),
    }[stat]
    for key in keys:
        if key in node:
            return node[key]
    return None


# --------------------------------------------------------------------------- #
# Percentiles
# --------------------------------------------------------------------------- #


def _percentile_pairs(raw: Any) -> List[Tuple[float, float]]:
    """Accept `[[95, 12.5], ...]`, `[{"percentile": 95, "value": 12.5}, ...]`
    and `[{"p": 95, "v": 12.5}]` shapes from the tools that emit percentile lists.
    """
    pairs: List[Tuple[float, float]] = []
    if not isinstance(raw, list):
        return pairs
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            p, v = _number(item[0]), _number(item[1])
        elif isinstance(item, dict):
            p = _number(item.get("percentile", item.get("p", item.get("pct"))))
            v = _number(item.get("value", item.get("v", item.get("latency"))))
        else:
            continue
        if p is None or v is None:
            continue
        pairs.append((p, v))
    return pairs


def _normalize_percentile_scale(pairs: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """vLLM emits 0-100 (`--metric-percentiles 99`); some tools emit 0-1."""
    if not pairs:
        return []
    if all(0.0 <= p <= 1.0 for p, _ in pairs):
        return [(p * 100.0, v) for p, v in pairs]
    return list(pairs)


def percentile_value(
    pairs: Sequence[Tuple[float, float]],
    target: float,
    tolerance: float = 1.0,
) -> Tuple[Optional[float], bool]:
    """Value at `target`, and whether it was interpolated.

    Exact when the source reported the target percentile. Interpolated only
    between two reported neighbours, and never extrapolated past the ends:
    calling a p90 the p95 would understate the tail exactly where a gate looks.
    """
    ordered = sorted(pairs)
    if not ordered:
        return None, False
    for p, v in ordered:
        if abs(p - target) <= tolerance:
            return v, False
    lower = [pair for pair in ordered if pair[0] < target]
    upper = [pair for pair in ordered if pair[0] > target]
    if not lower or not upper:
        return None, False
    lo, hi = lower[-1], upper[0]
    if hi[0] == lo[0]:
        return lo[1], False
    ratio = (target - lo[0]) / (hi[0] - lo[0])
    return lo[1] + (hi[1] - lo[1]) * ratio, True


# --------------------------------------------------------------------------- #
# Layout detection
# --------------------------------------------------------------------------- #


def _is_aiperf_block(node: Any) -> bool:
    return isinstance(node, dict) and "unit" in node and ("avg" in node or "mean" in node)


def detect_layout(raw: Any) -> str:
    """Identify the tool from documented markers only.

    Order matters: AIPerf declares a `schema_version` and a `unit` per metric,
    which no other layout does; vLLM's benchmark summary is a flat dict with
    `mean_ttft_ms`; GuideLLM wraps runs in `benchmarks` with a `metrics` block.
    """
    if isinstance(raw, dict) and "schema_version" in raw:
        if any(_is_aiperf_block(v) for k, v in raw.items() if k not in ("run_info",)):
            return AIPERF

    if isinstance(raw, dict) and (
        "mean_ttft_ms" in raw
        or "percentiles_ttft_ms" in raw
        or "request_goodput" in raw
    ):
        return VLLM

    candidates = []
    if isinstance(raw, dict):
        if isinstance(raw.get("benchmarks"), (list, dict)):
            candidates.append(raw["benchmarks"])
    elif isinstance(raw, list):
        candidates.append(raw)
    for candidate in candidates:
        items = candidate if isinstance(candidate, list) else [candidate]
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("metrics"), dict):
                return GUIDELLM
    return GENERIC


# --------------------------------------------------------------------------- #
# Layout-specific readers
# --------------------------------------------------------------------------- #


def _read_vllm(raw: Dict[str, Any], result: BenchResult) -> None:
    """vLLM `vllm bench serve --save-result` summary.

    Fields follow `vllm.benchmarks.serve.BenchmarkResult`: percentiles arrive as
    `percentiles_ttft_ms` pairs, not as `p95_ttft_ms` scalars. Older scripts and
    our own fixtures wrote the scalar form, so both are read.
    """
    notes = result.notes
    result.model = raw.get("model_id") or raw.get("model")
    completed = raw.get("completed")
    if isinstance(completed, int):
        result.num_requests = completed
    duration = _number(raw.get("benchmark_duration"))
    if duration is not None:
        result.duration_s = duration

    for prefix, mean_attr, p95_attr, p99_attr in (
        ("ttft", "ttft_mean_ms", "ttft_p95_ms", "ttft_p99_ms"),
        ("tpot", "tpot_mean_ms", "tpot_p95_ms", "tpot_p99_ms"),
    ):
        setattr(result, mean_attr, _number(raw.get(f"mean_{prefix}_ms")))
        scalar95 = _number(raw.get(f"p95_{prefix}_ms"))
        scalar99 = _number(raw.get(f"p99_{prefix}_ms"))
        if scalar95 is not None:
            setattr(result, p95_attr, scalar95)
        if scalar99 is not None:
            setattr(result, p99_attr, scalar99)

        pairs = _normalize_percentile_scale(_percentile_pairs(raw.get(f"percentiles_{prefix}_ms")))
        for target, attr in ((95.0, p95_attr), (99.0, p99_attr)):
            if getattr(result, attr) is not None:
                continue
            value, interpolated = percentile_value(pairs, target)
            if value is None:
                if pairs:
                    notes.append(
                        f"{prefix}: source reports percentiles "
                        f"{sorted(int(p) for p, _ in pairs)} with no p{int(target)}, left empty"
                    )
                continue
            setattr(result, attr, value)
            if interpolated:
                notes.append(
                    f"{prefix}: p{int(target)} interpolated between the reported neighbours"
                )

    result.request_throughput = _number(raw.get("request_throughput"))
    result.output_throughput = _number(raw.get("output_throughput"))
    result.total_token_throughput = _number(raw.get("total_token_throughput"))

    # Workload shape: mean prompt and output length over completed requests.
    # `gate --traffic` compares these with the production length histograms.
    if isinstance(completed, (int, float)) and completed > 0:
        total_input = _number(raw.get("total_input"))
        total_output = _number(raw.get("total_output"))
        if total_input is not None:
            result.extra["prompt_tokens_mean"] = total_input / completed
        if total_output is not None:
            result.extra["output_tokens_mean"] = total_output / completed

    goodput = _number(raw.get("request_goodput"))
    if goodput is not None:
        result.extra["request_goodput"] = goodput

    # Inter-token latency is not TPOT: ITL is the gap between adjacent tokens,
    # TPOT divides the decode window by (tokens - 1). Keep them apart.
    itl = _number(raw.get("mean_itl_ms"))
    if itl is not None:
        result.extra["itl_mean_ms"] = itl
        if result.tpot_mean_ms is None:
            notes.append(
                "only inter-token latency was reported; TPOT is left empty because the "
                "two measure different intervals"
            )

    for key, target in (("ttfts", "ttft"), ("tpots", "tpot")):
        values = raw.get(key)
        if isinstance(values, list) and values and all(_number(v) is not None for v in values):
            samples = [float(v) for v in values]  # type: ignore[arg-type]
            if target == "ttft":
                result.raw_ttft_ms = samples
            else:
                result.raw_tpot_ms = samples


def _read_aiperf(raw: Dict[str, Any], result: BenchResult) -> None:
    """AIPerf `profile_export_aiperf.json` (schema 1.0-1.7).

    Every metric is a block carrying `unit` plus `avg` and, for record metrics,
    `p50`/`p90`/`p95`/`p99`. The unit is authoritative here: it is the only
    layout that states it, so nothing needs to be assumed.
    """
    notes = result.notes

    def block(name: str) -> Optional[Dict[str, Any]]:
        for key, value in raw.items():
            if not isinstance(value, dict) or not _is_aiperf_block(value):
                continue
            normalized = str(key).lower().removeprefix("network_adjusted_")
            if normalized == name:
                return value
        return None

    def latency(name: str, label: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        node = block(name)
        if node is None:
            return None, None, None
        unit = node.get("unit")
        mean = _in_ms(_stat_from_distribution(node, "mean"), unit, notes, f"{label} mean")
        p95 = _in_ms(_stat_from_distribution(node, "p95"), unit, notes, f"{label} p95")
        p99 = _in_ms(_stat_from_distribution(node, "p99"), unit, notes, f"{label} p99")
        return mean, p95, p99

    result.ttft_mean_ms, result.ttft_p95_ms, result.ttft_p99_ms = latency(
        "time_to_first_token", "TTFT"
    )
    result.tpot_mean_ms, result.tpot_p95_ms, result.tpot_p99_ms = latency(
        "time_per_output_token", "TPOT"
    )

    itl = block("inter_token_latency")
    if itl is not None:
        itl_mean = _in_ms(_stat_from_distribution(itl, "mean"), itl.get("unit"), notes, "ITL mean")
        if itl_mean is not None:
            result.extra["itl_mean_ms"] = itl_mean
        if result.tpot_mean_ms is None:
            notes.append(
                "AIPerf reports inter-token latency; TPOT is left empty because the two "
                "measure different intervals"
            )

    request_latency = block("request_latency")
    if request_latency is not None:
        e2el = _in_ms(
            _stat_from_distribution(request_latency, "p99"),
            request_latency.get("unit"),
            notes,
            "E2EL p99",
        )
        if e2el is not None:
            result.extra["e2el_p99_ms"] = e2el

    def scalar(name: str) -> Optional[float]:
        node = block(name)
        if node is None:
            return None
        return _number(_stat_from_distribution(node, "mean"))

    result.request_throughput = scalar("request_throughput")
    result.output_throughput = scalar("output_token_throughput")
    count = scalar("request_count")
    if count is not None:
        result.num_requests = int(count)

    metadata = raw.get("run_info")
    if isinstance(metadata, dict) and isinstance(metadata.get("model"), str):
        result.model = metadata["model"]


def _find_model(node: Any) -> Optional[str]:
    """Walk a config subtree for the model identity, whatever it is nested under."""
    if isinstance(node, dict):
        for key in ("model", "model_id", "model_name"):
            value = node.get(key)
            if isinstance(value, str) and value.strip():
                return value
        for value in node.values():
            found = _find_model(value)
            if found:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_model(item)
            if found:
                return found
    return None


def _distribution(node: Any) -> Optional[Dict[str, Any]]:
    """GuideLLM wraps each metric in `{successful, incomplete, errored, total}`."""
    if not isinstance(node, dict):
        return None
    total = node.get("total")
    if isinstance(total, dict):
        return total
    return node if _stat_from_distribution(node, "mean") is not None else None


def _read_guidellm(raw: Any, result: BenchResult) -> None:
    """GuideLLM `benchmarks.json`.

    Documented metric paths are `time_to_first_token_ms.total`,
    `time_per_output_token_ms.total`, `inter_token_latency_ms.total` and
    `request_latency.total`. The first three are milliseconds, `request_latency`
    is seconds — the one place in this file where the unit is not in the name.
    """
    notes = result.notes

    runs: List[Dict[str, Any]] = []
    if isinstance(raw, list):
        runs = [r for r in raw if isinstance(r, dict)]
    elif isinstance(raw, dict):
        inner = raw.get("benchmarks")
        if isinstance(inner, list):
            runs = [r for r in inner if isinstance(r, dict)]
        elif isinstance(inner, dict):
            runs = [inner]
    if not runs:
        return
    if len(runs) > 1:
        notes.append(f"GuideLLM file holds {len(runs)} runs; judged the last one")

    run = runs[-1]
    metrics = run.get("metrics")
    if not isinstance(metrics, dict):
        return

    result.model = _find_model(run.get("config") or run.get("backend"))
    duration = _number(run.get("duration"))
    if duration is not None:
        result.duration_s = duration

    def find(*names: str) -> Optional[Dict[str, Any]]:
        for key, value in metrics.items():
            if str(key).lower() in names:
                dist = _distribution(value)
                if dist is not None:
                    return dist
        return None

    for names, label, mean_attr, p95_attr, p99_attr in (
        (("time_to_first_token_ms",), "TTFT", "ttft_mean_ms", "ttft_p95_ms", "ttft_p99_ms"),
        (("time_per_output_token_ms",), "TPOT", "tpot_mean_ms", "tpot_p95_ms", "tpot_p99_ms"),
    ):
        node = find(*names)
        if node is None:
            continue
        unit = "ms"  # documented in the field name
        setattr(result, mean_attr, _in_ms(_stat_from_distribution(node, "mean"), unit, notes, f"{label} mean"))
        setattr(result, p95_attr, _in_ms(_stat_from_distribution(node, "p95"), unit, notes, f"{label} p95"))
        setattr(result, p99_attr, _in_ms(_stat_from_distribution(node, "p99"), unit, notes, f"{label} p99"))

    itl_node = find("inter_token_latency_ms")
    if itl_node is not None:
        itl = _in_ms(_stat_from_distribution(itl_node, "mean"), "ms", notes, "ITL mean")
        if itl is not None:
            result.extra["itl_mean_ms"] = itl

    e2el_node = find("request_latency")
    if e2el_node is not None:
        # Documented as seconds, unlike the *_ms metrics around it.
        e2el = _in_ms(_stat_from_distribution(e2el_node, "mean"), "s", notes, "E2EL mean")
        if e2el is not None:
            result.extra["e2el_mean_ms"] = e2el

    # GuideLLM's `*_per_second` fields are window-level rates, not per-request
    # rates: `rate_distribution_from_timings` weights events by interval
    # duration, so the mean is the throughput over the measurement window.
    # `request_goodput` is documented as computed over the same window, which
    # is what makes the two comparable.
    for key, attr in (
        ("requests_per_second", "request_throughput"),
        ("output_tokens_per_second", "output_throughput"),
        ("tokens_per_second", "total_token_throughput"),
    ):
        node = find(key)
        if node is None:
            continue
        value = _number(_stat_from_distribution(node, "mean"))
        if value is not None:
            setattr(result, attr, value)

    goodput_node = find("request_goodput")
    if goodput_node is not None:
        goodput = _number(_stat_from_distribution(goodput_node, "mean"))
        if goodput is not None:
            result.extra["request_goodput"] = goodput

    attainment = _number(run.get("metrics", {}).get("slo_attainment"))
    if attainment is not None:
        result.extra["slo_attainment"] = attainment


# --------------------------------------------------------------------------- #
# Generic fallback (unchanged behaviour, but it now announces itself)
# --------------------------------------------------------------------------- #

TTFT_KEYS = ("ttft", "time_to_first_token", "time to first token")
TPOT_KEYS = ("tpot", "time_per_output_token")
ITL_KEYS = ("itl", "inter_token_latency", "inter token latency")


def _walk(node: Any, path: str = "") -> Iterable[tuple]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _walk(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        numeric = node and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in node
        )
        if numeric:
            yield path, node
        else:
            for index, item in enumerate(node):
                yield from _walk(item, f"{path}[{index}]")
    else:
        yield path, node


def _match(path: str, patterns: Iterable[str]) -> bool:
    leaf = path.split(".")[-1].lower()
    return any(p in leaf for p in patterns)


def _stat_key(path: str) -> Optional[str]:
    leaf = path.split(".")[-1].lower()
    if any(k in leaf for k in ("p99", "99th")):
        return "p99"
    if any(k in leaf for k in ("p95", "95th")):
        return "p95"
    if any(k in leaf for k in ("p50", "median")):
        return "p50"
    if "mean" in leaf or "avg" in leaf or "average" in leaf:
        return "mean"
    return None


def _pick(nodes: List[tuple], patterns: Iterable[str], stat: str) -> Optional[float]:
    # Prefer the shortest matching path: top-level metrics beat nested copies.
    best = None
    best_len = 10**9
    for path, value in nodes:
        num = _number(value)
        if num is None or not _match(path, patterns):
            continue
        if _stat_key(path) != stat:
            continue
        if len(path) < best_len:
            best, best_len = num, len(path)
    return best


def _pick_throughput(nodes: List[tuple], kind: str) -> Optional[float]:
    best = None
    best_len = 10**9
    for path, value in nodes:
        num = _number(value)
        if num is None:
            continue
        leaf = path.split(".")[-1].lower()
        if kind == "output" and "output" not in leaf:
            continue
        if kind == "request" and not any(k in leaf for k in ("request", "req")):
            continue
        if kind == "total" and "total" not in leaf:
            continue
        if "throughput" not in leaf and "tokens_per_second" not in leaf:
            continue
        if len(path) < best_len:
            best, best_len = num, len(path)
    return best


def _read_generic(raw: Any, result: BenchResult) -> None:
    notes = result.notes
    notes.append(
        "layout not recognized: fields were matched by name, so a value may be "
        "taken from the wrong field — verify the numbers against the source file"
    )
    nodes = list(_walk(raw))

    for key, value in nodes:
        if key.split(".")[-1].lower() in ("model_id", "model", "model_name") and isinstance(
            value, str
        ):
            result.model = value
            break
    for key, value in nodes:
        leaf = key.split(".")[-1].lower()
        if leaf in ("completed", "num_prompts", "request_count") and isinstance(value, int):
            result.num_requests = value
            break
    for key, value in nodes:
        leaf = key.split(".")[-1].lower()
        if leaf in ("benchmark_duration", "duration", "duration_s"):
            num = _number(value)
            if num:
                result.duration_s = num
                break

    result.ttft_mean_ms = _pick(nodes, TTFT_KEYS, "mean")
    result.ttft_p95_ms = _pick(nodes, TTFT_KEYS, "p95")
    result.ttft_p99_ms = _pick(nodes, TTFT_KEYS, "p99")
    result.tpot_mean_ms = _pick(nodes, TPOT_KEYS, "mean")
    result.tpot_p95_ms = _pick(nodes, TPOT_KEYS, "p95")
    result.tpot_p99_ms = _pick(nodes, TPOT_KEYS, "p99")

    itl = _pick(nodes, ITL_KEYS, "mean")
    if itl is not None and result.tpot_mean_ms is None:
        result.extra["itl_mean_ms"] = itl
        notes.append("found an inter-token latency field; it is not used as TPOT")

    result.output_throughput = _pick_throughput(nodes, "output")
    result.request_throughput = _pick_throughput(nodes, "request")
    result.total_token_throughput = _pick_throughput(nodes, "total")

    for key, value in nodes:
        if not isinstance(value, list) or not value:
            continue
        if not all(isinstance(v, (int, float)) for v in value):
            continue
        lowered = key.lower()
        if any(p in lowered for p in ("ttft", "time_to_first_token")):
            result.raw_ttft_ms = [float(v) for v in value]
        elif any(p in lowered for p in ("tpot", "time_per_output_token")):
            result.raw_tpot_ms = [float(v) for v in value]


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def _check_internal_order(result: BenchResult) -> None:
    """Flag values that contradict each other, whatever the source claimed.

    These are order relations that hold for any distribution, so a violation
    means the fields were read from the wrong place rather than that the model
    behaved strangely.
    """
    notes = result.notes
    for label, mean, p95, p99 in (
        ("TTFT", result.ttft_mean_ms, result.ttft_p95_ms, result.ttft_p99_ms),
        ("TPOT", result.tpot_mean_ms, result.tpot_p95_ms, result.tpot_p99_ms),
    ):
        if p95 is not None and p99 is not None and p99 < p95:
            notes.append(f"{label}: p99 ({p99:g}) is below p95 ({p95:g}) — check the source fields")
        if mean is not None and p95 is not None and p95 < mean:
            notes.append(f"{label}: p95 ({p95:g}) is below the mean ({mean:g}) — check the source fields")
    if (
        result.output_throughput is not None
        and result.total_token_throughput is not None
        and result.total_token_throughput < result.output_throughput
    ):
        notes.append("total token throughput is below output throughput — check the source fields")


def parse(path: str, layout: Optional[str] = None) -> BenchResult:
    """Parse one benchmark file.

    `layout` forces a reader by name (`vllm`, `aiperf`, `guidellm`,
    `generic`) for files whose markers are missing.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    result = BenchResult(source_file=path)

    chosen = (layout or detect_layout(raw)).lower()
    result.layout = chosen
    if chosen == VLLM and isinstance(raw, dict):
        _read_vllm(raw, result)
    elif chosen == AIPERF and isinstance(raw, dict):
        _read_aiperf(raw, result)
    elif chosen == GUIDELLM:
        _read_guidellm(raw, result)
    else:
        result.layout = GENERIC
        _read_generic(raw, result)

    _check_internal_order(result)
    return result
