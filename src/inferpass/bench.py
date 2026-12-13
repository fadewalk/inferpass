"""Parsers for benchmark output produced by vLLM, GuideLLM and AIPerf.

We deliberately do not re-implement benchmarking. InferPass reads the JSON that
existing tools already emit, normalizes it into one shape, and judges it. That
keeps the tool honest: it is a gate, not another load generator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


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


TTFT_KEYS = ("ttft", "time_to_first_token", "time to first token")
TPOT_KEYS = ("tpot", "time_per_output_token", "inter_token_latency", "itl")
TPUT_KEYS = ("throughput", "tokens_per_second", "tps")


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


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _pick(
    nodes: List[tuple],
    patterns: Iterable[str],
    stat: str,
) -> Optional[float]:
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


def parse(path: str) -> BenchResult:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    nodes = list(_walk(raw))
    result = BenchResult(source_file=path)

    for key, value in nodes:
        if key.split(".")[-1].lower() in ("model_id", "model", "model_name") and isinstance(
            value, str
        ):
            result.model = value
            break
    for key, value in nodes:
        leaf = key.split(".")[-1].lower()
        if leaf in ("completed", "num_prompts", "request_count") and isinstance(
            value, int
        ):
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

    return result
