"""A minimal Prometheus text-format reader.

`observe` has to work on what an operator can actually get out of a running
service: `curl localhost:8000/metrics > snapshot.txt`, or one query exported
from Prometheus. That is the text exposition format, and parsing it needs about
a hundred lines — not a client library and not a running Prometheus.

Supported: comments, labels, escaped label values, `+Inf`/`NaN`, integer and
scientific notation. Ignored: timestamps (a snapshot has no use for them) and
exemplars.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

_ESCAPES = {"n": "\n", "\\": "\\", '"': '"'}


@dataclass(frozen=True)
class Sample:
    name: str
    labels: Dict[str, str] = field(default_factory=dict)
    value: float = 0.0


def _unquote(raw: str) -> str:
    out = []
    i = 0
    while i < len(raw):
        char = raw[i]
        if char == "\\" and i + 1 < len(raw):
            out.append(_ESCAPES.get(raw[i + 1], raw[i + 1]))
            i += 2
            continue
        out.append(char)
        i += 1
    return "".join(out)


_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_.:]*)\s*=\s*"((?:[^"\\]|\\.)*)"')


def _split_labels(body: str) -> Dict[str, str]:
    return {m.group(1): _unquote(m.group(2)) for m in _LABEL_RE.finditer(body)}


def _parse_line(line: str) -> Optional[Sample]:
    brace = line.find("{")
    if brace == -1:
        parts = line.split()
        if len(parts) < 2:
            return None
        try:
            return Sample(parts[0], {}, float(parts[1]))
        except ValueError:
            return None

    name = line[:brace].strip()
    depth = 0
    in_quote = False
    end = -1
    index = brace
    while index < len(line):
        char = line[index]
        if in_quote and char == "\\":
            index += 2
            continue
        if char == '"':
            in_quote = not in_quote
        elif not in_quote:
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index
                    break
        index += 1
    if end == -1:
        return None

    labels = _split_labels(line[brace + 1 : end])
    rest = line[end + 1 :].split()
    if not rest:
        return None
    try:
        return Sample(name, labels, float(rest[0]))
    except ValueError:
        return None


def parse(text: str) -> List[Sample]:
    """Parse Prometheus text exposition format. Unknown lines are skipped."""
    samples: List[Sample] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        sample = _parse_line(line)
        if sample is not None:
            samples.append(sample)
    return samples


def total(samples: Iterable[Sample], name: str) -> Optional[float]:
    """Sum every series of `name`. None when the metric is absent."""
    found = [s.value for s in samples if s.name == name]
    if not found:
        return None
    return float(sum(found))


def gauge(samples: Iterable[Sample], name: str) -> Optional[float]:
    """A gauge with several label sets is ambiguous; take the max, and let the
    caller report the ambiguity via `series()` when it matters."""
    found = [s.value for s in samples if s.name == name]
    if not found:
        return None
    return float(max(found))


def series(samples: Iterable[Sample], name: str) -> List[Sample]:
    return [s for s in samples if s.name == name]


def buckets(samples: Iterable[Sample], name: str) -> List[Tuple[float, float]]:
    """Cumulative buckets for histogram `name`, sorted by upper bound.

    `name` is the bare metric name (`vllm:time_to_first_token_seconds`); the
    `_bucket` suffix is added here so callers cannot get it wrong.
    """
    grouped: Dict[float, float] = {}
    for sample in samples:
        if sample.name != name + "_bucket":
            continue
        le = sample.labels.get("le")
        if le is None:
            continue
        try:
            bound = float(le)
        except ValueError:
            continue
        grouped[bound] = grouped.get(bound, 0.0) + sample.value
    return sorted(grouped.items())


def quantile(table: List[Tuple[float, float]], q: float) -> Optional[float]:
    """`histogram_quantile` from Prometheus, including its behaviour at +Inf.

    Linear interpolation inside the bucket the rank falls into, and the previous
    bucket's upper bound when the rank lands in the +Inf bucket — which is a
    lower bound on the true value, not an estimate of it.
    """
    if not table or not (0.0 <= q <= 1.0):
        return None
    total_count = table[-1][1]
    if total_count <= 0:
        return None
    if len(table) == 1:
        bound = table[0][0]
        return None if math.isinf(bound) else bound

    rank = q * total_count
    previous_bound, previous_count = 0.0, 0.0
    for bound, cumulative in table:
        if cumulative < rank:
            previous_bound, previous_count = bound, cumulative
            continue
        if math.isinf(bound):
            return previous_bound
        if cumulative == previous_count:
            return bound
        span = bound - previous_bound
        return previous_bound + span * (rank - previous_count) / (cumulative - previous_count)
    return table[-1][0] if not math.isinf(table[-1][0]) else None


def ratio_below(table: List[Tuple[float, float]], threshold: float) -> Optional[float]:
    """Fraction of observations at or below `threshold`, from cumulative buckets.

    Interpolates like `quantile` so a threshold between two bucket bounds still
    yields a number instead of snapping to the nearest bound.
    """
    if not table:
        return None
    total_count = table[-1][1]
    if total_count <= 0:
        return None
    previous_bound, previous_count = 0.0, 0.0
    for bound, cumulative in table:
        if bound >= threshold:
            if math.isinf(bound):
                return 1.0
            if cumulative == previous_count:
                return previous_count / total_count
            if threshold <= previous_bound:
                return previous_count / total_count
            span = bound - previous_bound
            inside = (threshold - previous_bound) / span if span > 0 else 0.0
            return (previous_count + inside * (cumulative - previous_count)) / total_count
        previous_bound, previous_count = bound, cumulative
    return 1.0
