"""What the server says it is, next to what the change declared it should be.

A gate compares two benchmark files. Both files are measurements of whatever
was actually running — and that is the assumption this module exists to check.
A flag can silently fall back (an FP8 KV cache request on a part or version
that does not support it), a name can change between engine versions, and a
benchmark can end up pointed at the previous replica. The numbers are then
real, the comparison is valid, and the verdict answers a question nobody asked.

The operator (or CI) writes one small JSON file from the server the candidate
benchmark ran against — the model list, the metric labels, the engine version:

    {
      "declared": {"model": "Qwen/Qwen3-32B", "kv_cache_dtype": "fp8"},
      "observed": {"model": "Qwen/Qwen3-32B", "kv_cache_dtype": "auto"}
    }

Every key in `declared` must be confirmed by `observed` for the run to count as
"as declared". A key absent from `observed` is `unobserved`; a key with another
value is `mismatched`. Neither turns a PASS into FAIL — a wrong claim is not a
regression, it is evidence that the verdict is about something else — but both
cap the verdict at WARN and are named in the report.

Comparison is deliberately forgiving about spelling (`Qwen/Qwen3-32B` equals
`qwen3-32b` for `model`; `v0.31.0` equals `0.31.0` for `engine_version`) and
unforgiving about values. If a field cannot be compared as a scalar it is a
usage error, not a guess.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

MATCHED = "matched"
MISMATCHED = "mismatched"
UNOBSERVED = "unobserved"


@dataclass
class FieldCheck:
    key: str
    declared: Any
    observed: Any = None
    status: str = UNOBSERVED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "declared": self.declared,
            "observed": self.observed,
            "status": self.status,
        }


@dataclass
class Readback:
    source_file: str
    declared: Dict[str, Any]
    observed: Dict[str, Any]
    checks: List[FieldCheck] = field(default_factory=list)

    @property
    def mismatched(self) -> List[FieldCheck]:
        return [c for c in self.checks if c.status == MISMATCHED]

    @property
    def unobserved(self) -> List[FieldCheck]:
        return [c for c in self.checks if c.status == UNOBSERVED]

    @property
    def verified(self) -> bool:
        return bool(self.checks) and all(c.status == MATCHED for c in self.checks)

    def with_benchmark_model(self, model: Optional[str]) -> "Readback":
        """Add a check tying the observed server to the benchmark file's model.

        Only added when both sides name a model. The benchmark file records what
        it was told it was measuring; the readback records what the server said
        it was serving. If those disagree, the readback came from somewhere else.
        """
        if not model or not isinstance(self.observed.get("model"), str):
            return self
        observed = self.observed["model"]
        status = MATCHED if _same("model", model, observed) else MISMATCHED
        extra = FieldCheck(
            key="model (benchmark file vs readback)",
            declared=model,
            observed=observed,
            status=status,
        )
        return Readback(
            source_file=self.source_file,
            declared=self.declared,
            observed=self.observed,
            checks=[*self.checks, extra],
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file": self.source_file,
            "verified": self.verified,
            "checked": len(self.checks),
            "matched": sum(1 for c in self.checks if c.status == MATCHED),
            "fields": [c.to_dict() for c in self.checks],
        }


def _scalar(value: Any, where: str) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise ValueError(
        f"{where} must be a scalar (string, number, boolean or null); "
        f"got {type(value).__name__}"
    )


def _same(key: str, declared: Any, observed: Any) -> bool:
    """Compare two scalar values the way a human reading a config would.

    Numbers compare numerically (32768 == 32768.0). Strings compare case- and
    whitespace-insensitively. Two keys get one extra allowance because the same
    thing is spelled differently by different tools: `model` drops the org
    prefix, `engine_version` drops a leading `v`.
    """
    if isinstance(declared, bool) or isinstance(observed, bool):
        return declared is observed
    if isinstance(declared, (int, float)) and isinstance(observed, (int, float)):
        return float(declared) == float(observed)
    if isinstance(declared, str) and isinstance(observed, str):
        left = declared.strip().casefold()
        right = observed.strip().casefold()
        if key == "model":
            left = left.rsplit("/", 1)[-1]
            right = right.rsplit("/", 1)[-1]
        elif key == "engine_version":
            left = left.lstrip("v")
            right = right.lstrip("v")
        return left == right
    return declared == observed


def parse(path: str) -> Readback:
    file = Path(path)
    text = file.read_text(encoding="utf-8")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be an object with declared/observed")
    declared = raw.get("declared")
    observed = raw.get("observed")
    if not isinstance(declared, dict) or not declared:
        raise ValueError(
            f"{path}: `declared` must be a non-empty object — the fields this "
            "change claims to be testing"
        )
    if not isinstance(observed, dict) or not observed:
        raise ValueError(
            f"{path}: `observed` must be a non-empty object — what the server "
            "reported back"
        )
    clean_declared = {
        str(key): _scalar(value, f"declared.{key}") for key, value in declared.items()
    }
    clean_observed = {
        str(key): _scalar(value, f"observed.{key}") for key, value in observed.items()
    }

    checks: List[FieldCheck] = []
    for key, want in clean_declared.items():
        if key not in clean_observed or clean_observed[key] is None:
            checks.append(
                FieldCheck(key=key, declared=want, observed=clean_observed.get(key))
            )
            continue
        got = clean_observed[key]
        status = MATCHED if _same(key, want, got) else MISMATCHED
        checks.append(FieldCheck(key=key, declared=want, observed=got, status=status))

    return Readback(
        source_file=path,
        declared=clean_declared,
        observed=clean_observed,
        checks=checks,
    )