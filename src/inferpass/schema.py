"""Configuration schema for inferpass.

Everything is plain dataclasses so the tool stays dependency-light and can run
inside a CI container with nothing but Python + PyYAML.

Validation happens once, in `plan_from_dict`. A plan that reaches the estimator
is guaranteed to be structurally sound and numerically sane: no zero divisors, no
negative token counts, no TP wider than the machine.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


class ConfigError(ValueError):
    """Raised when a plan file is structurally invalid."""


DTYPE_BYTES = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
    "awq": 0.5,
    "gptq": 0.5,
    "nvfp4": 0.5,
}

# dtypes that execute on the tensor cores at the FP8 rate (2x the BF16 rate on
# Hopper and Blackwell). Only used to pick a peak FLOPS number, not to change
# memory accounting.
FP8_FAMILY = {"fp8", "int8"}

COST_BASES = ("tp", "count")


@dataclass
class ModelSpec:
    name: str
    params_b: float
    layers: int
    hidden: int
    kv_heads: int
    head_dim: int
    dtype: str = "bf16"
    active_params_b: Optional[float] = None
    # Optional expert/MoE metadata, used only for reporting.
    experts: Optional[int] = None
    # Multi-head latent attention (DeepSeek-style) stores one latent per token
    # instead of a separate K and V per head. The formula below does not apply.
    use_mla: bool = False

    @property
    def dtype_bytes(self) -> float:
        key = self.dtype.lower()
        if key not in DTYPE_BYTES:
            raise ConfigError(
                f"unknown dtype {self.dtype!r}; expected one of {sorted(DTYPE_BYTES)}"
            )
        return DTYPE_BYTES[key]

    @property
    def weight_bytes(self) -> float:
        return self.params_b * 1e9 * self.dtype_bytes

    @property
    def kv_bytes_per_token(self) -> float:
        """KV cache bytes for one token of context (K and V, all layers).

        Matches vLLM: page = 2 (K/V) * block_size * num_kv_heads * head_size *
        dtype_bytes; per token the block_size factor drops out. See
        docs/REFERENCES.md. MLA models store a single latent vector and are
        intentionally not modelled here.
        """
        if self.use_mla:
            raise ConfigError(
                f"{self.name} uses MLA; the per-token KV formula in this version "
                "assumes separate K and V tensors. Provide kv_bytes_per_token "
                "explicitly once MLA support lands."
            )
        return 2.0 * self.layers * self.kv_heads * self.head_dim * self.dtype_bytes

    @property
    def effective_params_b(self) -> float:
        """Active parameters: matters for MoE compute, not for weight bytes."""
        return self.active_params_b or self.params_b

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "params_b": self.params_b,
            "active_params_b": self.active_params_b,
            "layers": self.layers,
            "hidden": self.hidden,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "dtype": self.dtype,
            "experts": self.experts,
            "use_mla": self.use_mla,
        }


@dataclass
class HardwareSpec:
    name: str
    count: int = 1
    tp: int = 1
    vram_gb: Optional[float] = None
    bw_gbps: Optional[float] = None
    # Dense (not sparse) peak, which is what a serving engine actually sees.
    tflops_bf16: Optional[float] = None
    tflops_fp8: Optional[float] = None
    hourly_usd: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "count": self.count,
            "tp": self.tp,
            "vram_gb": self.vram_gb,
            "bw_gbps": self.bw_gbps,
            "tflops_bf16": self.tflops_bf16,
            "tflops_fp8": self.tflops_fp8,
            "hourly_usd": self.hourly_usd,
        }


@dataclass
class SLOSpec:
    ttft_ms: float = 1000.0
    tpot_ms: float = 50.0
    attainment: float = 0.99

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ttft_ms": self.ttft_ms,
            "tpot_ms": self.tpot_ms,
            "attainment": self.attainment,
        }


@dataclass
class WorkloadSpec:
    prompt_tokens: int = 1024
    output_tokens: int = 512
    target_qps: Optional[float] = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "target_qps": self.target_qps,
        }


@dataclass
class PrefixCacheSpec:
    """How much of each prompt is expected to come from the prefix cache.

    `hit_rate` is the share of prompt tokens served from cache (0 <= h < 1).
    `working_set_tokens` is the number of distinct prefix tokens the traffic
    draws on. When the working set does not fit in the KV pool, the hit rate is
    not sustainable: the estimator falls back to h = 0 and says so.
    """

    hit_rate: float
    working_set_tokens: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hit_rate": self.hit_rate,
            "working_set_tokens": self.working_set_tokens,
        }


@dataclass
class Options:
    gpu_mem_util: float = 0.90
    decode_efficiency: float = 0.72
    prefill_efficiency: float = 0.45
    queue_factor: float = 0.15
    max_num_seqs: int = 256
    overhead_gb: float = 2.0
    # Fraction of KV pool we allow to be occupied before calling it saturated.
    kv_watermark: float = 0.95
    # How the hourly bill is attributed to this configuration:
    #   "tp"    -> charge only the GPUs the shards actually occupy (default;
    #              right for comparing TP degrees on the same machine)
    #   "count" -> charge the whole node, which is what you pay if the node is
    #              dedicated and cannot be shared by another replica
    cost_basis: str = "tp"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gpu_mem_util": self.gpu_mem_util,
            "decode_efficiency": self.decode_efficiency,
            "prefill_efficiency": self.prefill_efficiency,
            "queue_factor": self.queue_factor,
            "max_num_seqs": self.max_num_seqs,
            "overhead_gb": self.overhead_gb,
            "kv_watermark": self.kv_watermark,
            "cost_basis": self.cost_basis,
        }


@dataclass
class Plan:
    model: ModelSpec
    hardware: HardwareSpec
    slo: SLOSpec = field(default_factory=SLOSpec)
    workload: WorkloadSpec = field(default_factory=WorkloadSpec)
    options: Options = field(default_factory=Options)
    prefix_cache: Optional[PrefixCacheSpec] = None
    source: str = "<inline>"

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model.to_dict(),
            "hardware": self.hardware.to_dict(),
            "slo": self.slo.to_dict(),
            "workload": self.workload.to_dict(),
            "options": self.options.to_dict(),
            "prefix_cache": (
                self.prefix_cache.to_dict() if self.prefix_cache is not None else None
            ),
        }


def _require(section: Dict[str, Any], key: str, where: str) -> Any:
    if key not in section or section[key] is None:
        raise ConfigError(f"missing required field {where}.{key}")
    return section[key]


def _expand_model_from_catalog(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Let a plan say only `model: {name: ...}` and inherit structure."""
    name = raw.get("name")
    if not name:
        return raw
    # Imported lazily: catalog depends on this module's dataclasses.
    from .catalog import MODELS

    canonical = MODELS.get(str(name))
    if canonical is None:
        for key, value in MODELS.items():
            if key.lower() == str(name).lower():
                canonical = value
                break
    if canonical is None:
        return raw
    for field_name in (
        "params_b",
        "layers",
        "hidden",
        "kv_heads",
        "head_dim",
        "active_params_b",
        "experts",
        "use_mla",
    ):
        if raw.get(field_name) is None:
            raw[field_name] = getattr(canonical, field_name)
    raw["name"] = canonical.name
    return raw


def model_from_dict(raw: Dict[str, Any]) -> ModelSpec:
    if not isinstance(raw, dict):
        raise ConfigError("`model` must be a mapping")
    raw = _expand_model_from_catalog(dict(raw))
    return ModelSpec(
        name=str(_require(raw, "name", "model")),
        params_b=float(_require(raw, "params_b", "model")),
        layers=int(_require(raw, "layers", "model")),
        hidden=int(raw.get("hidden", 4096)),
        kv_heads=int(_require(raw, "kv_heads", "model")),
        head_dim=int(raw.get("head_dim", 128)),
        dtype=str(raw.get("dtype", "bf16")),
        active_params_b=(
            float(raw["active_params_b"]) if raw.get("active_params_b") else None
        ),
        experts=int(raw["experts"]) if raw.get("experts") else None,
        use_mla=bool(raw.get("use_mla", False)),
    )


def hardware_from_dict(raw: Dict[str, Any]) -> HardwareSpec:
    if not isinstance(raw, dict):
        raise ConfigError("`hardware` must be a mapping")
    return HardwareSpec(
        name=str(_require(raw, "name", "hardware")),
        count=int(raw.get("count", 1)),
        tp=int(raw.get("tp", 1)),
        vram_gb=float(raw["vram_gb"]) if raw.get("vram_gb") else None,
        bw_gbps=float(raw["bw_gbps"]) if raw.get("bw_gbps") else None,
        tflops_bf16=(
            float(raw["tflops_bf16"]) if raw.get("tflops_bf16") else None
        ),
        tflops_fp8=float(raw["tflops_fp8"]) if raw.get("tflops_fp8") else None,
        hourly_usd=float(raw["hourly_usd"]) if raw.get("hourly_usd") else None,
    )


def plan_from_dict(raw: Dict[str, Any], source: str = "<inline>") -> Plan:
    if not isinstance(raw, dict):
        raise ConfigError("plan file must contain a mapping at the top level")
    slo_raw = raw.get("slo") or {}
    wl_raw = raw.get("workload") or {}
    opt_raw = raw.get("options") or {}
    pc_raw = raw.get("prefix_cache")
    prefix_cache = None
    if pc_raw is not None:
        if not isinstance(pc_raw, dict):
            raise ConfigError("prefix_cache must be a mapping")
        if pc_raw.get("hit_rate") is None:
            raise ConfigError("prefix_cache.hit_rate is required when prefix_cache is set")
        prefix_cache = PrefixCacheSpec(
            hit_rate=float(pc_raw["hit_rate"]),
            working_set_tokens=(
                int(pc_raw["working_set_tokens"])
                if pc_raw.get("working_set_tokens") is not None
                else None
            ),
        )
    plan = Plan(
        model=model_from_dict(_require(raw, "model", "plan")),
        hardware=hardware_from_dict(_require(raw, "hardware", "plan")),
        slo=SLOSpec(
            ttft_ms=float(slo_raw.get("ttft_ms", 1000.0)),
            tpot_ms=float(slo_raw.get("tpot_ms", 50.0)),
            attainment=float(slo_raw.get("attainment", 0.99)),
        ),
        workload=WorkloadSpec(
            prompt_tokens=int(wl_raw.get("prompt_tokens", 1024)),
            output_tokens=int(wl_raw.get("output_tokens", 512)),
            target_qps=(
                float(wl_raw["target_qps"]) if wl_raw.get("target_qps") else None
            ),
        ),
        options=Options(
            gpu_mem_util=float(opt_raw.get("gpu_mem_util", 0.90)),
            decode_efficiency=float(opt_raw.get("decode_efficiency", 0.72)),
            prefill_efficiency=float(opt_raw.get("prefill_efficiency", 0.45)),
            queue_factor=float(opt_raw.get("queue_factor", 0.15)),
            max_num_seqs=int(opt_raw.get("max_num_seqs", 256)),
            overhead_gb=float(opt_raw.get("overhead_gb", 2.0)),
            kv_watermark=float(opt_raw.get("kv_watermark", 0.95)),
            cost_basis=str(opt_raw.get("cost_basis", "tp")).lower(),
        ),
        prefix_cache=prefix_cache,
        source=source,
    )
    validate_plan(plan)
    return plan


def validate_plan(plan: Plan) -> None:
    """Fail fast with a message that names the offending field.

    Every check here guards a divisor or an assumption the estimator makes.
    A plan that passes this function cannot produce a division by zero.
    """
    m, h, s, w, o = (
        plan.model,
        plan.hardware,
        plan.slo,
        plan.workload,
        plan.options,
    )
    checks = [
        (m.params_b > 0, "model.params_b must be > 0"),
        (m.layers > 0, "model.layers must be > 0"),
        (m.hidden > 0, "model.hidden must be > 0"),
        (m.kv_heads > 0, "model.kv_heads must be > 0"),
        (m.head_dim > 0, "model.head_dim must be > 0"),
        (
            not m.use_mla,
            "MLA models (DeepSeek-style latent attention) are not supported in "
            "this version: they store one latent vector per token instead of K "
            "and V, so the per-token KV formula would be off by roughly an order "
            "of magnitude. See docs/REFERENCES.md before adding support.",
        ),
        (
            m.active_params_b is None or 0 < m.active_params_b <= m.params_b,
            "model.active_params_b must be > 0 and <= params_b",
        ),
        (h.count >= 1, "hardware.count must be >= 1"),
        (h.tp >= 1, "hardware.tp must be >= 1"),
        (h.tp <= h.count, "hardware.tp must be <= hardware.count"),
        (s.ttft_ms > 0, "slo.ttft_ms must be > 0"),
        (s.tpot_ms > 0, "slo.tpot_ms must be > 0"),
        (0 < s.attainment <= 1, "slo.attainment must be in (0, 1]"),
        (w.prompt_tokens >= 1, "workload.prompt_tokens must be >= 1"),
        (w.output_tokens >= 1, "workload.output_tokens must be >= 1"),
        (
            w.target_qps is None or w.target_qps > 0,
            "workload.target_qps must be > 0 when set",
        ),
        (0 < o.gpu_mem_util <= 1, "options.gpu_mem_util must be in (0, 1]"),
        (0 < o.kv_watermark <= 1, "options.kv_watermark must be in (0, 1]"),
        (
            0 < o.decode_efficiency <= 1,
            "options.decode_efficiency must be in (0, 1]",
        ),
        (
            0 < o.prefill_efficiency <= 1,
            "options.prefill_efficiency must be in (0, 1]",
        ),
        (o.queue_factor >= 0, "options.queue_factor must be >= 0"),
        (o.max_num_seqs >= 1, "options.max_num_seqs must be >= 1"),
        (o.overhead_gb >= 0, "options.overhead_gb must be >= 0"),
        (
            o.cost_basis in COST_BASES,
            f"options.cost_basis must be one of {list(COST_BASES)}",
        ),
        (
            plan.prefix_cache is None or 0 <= plan.prefix_cache.hit_rate < 1,
            "prefix_cache.hit_rate must be in [0, 1)",
        ),
        (
            plan.prefix_cache is None
            or plan.prefix_cache.working_set_tokens is None
            or plan.prefix_cache.working_set_tokens >= 1,
            "prefix_cache.working_set_tokens must be >= 1 when set",
        ),
    ]
    for ok, message in checks:
        if not ok:
            raise ConfigError(message)
