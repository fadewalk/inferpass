"""Built-in catalog of common accelerators and open-weight models.

Numbers are vendor datasheet **dense** peaks, not sparse ones: a serving engine
executes dense matrix multiplies, so the sparse number (usually 2x) would
double-count. Sources and the exact table used are listed in
docs/REFERENCES.md.

Every field can be overridden in the plan file; real deployments must be
calibrated against measured benchmarks. Prices are reference on-demand rates
and will be wrong for your contract -- override `hardware.hourly_usd`.
"""

from __future__ import annotations

from typing import Dict, Optional

from .schema import HardwareSpec, ModelSpec

# name -> (vram_gb, bw_gbps, tflops_bf16_dense, tflops_fp8_dense, hourly_usd)
# fp8 is None when the part has no FP8 tensor cores (Ampere, Ada consumer).
GPUS = {
    "H100-SXM-80GB": (80.0, 3350.0, 989.0, 1979.0, 3.00),
    "H100-PCIe-80GB": (80.0, 2000.0, 756.0, 1513.0, 2.50),
    "H200-SXM-141GB": (141.0, 4800.0, 989.0, 1979.0, 4.20),
    "B200-SXM-192GB": (192.0, 8000.0, 2250.0, 4500.0, 7.00),
    "A100-SXM-80GB": (80.0, 2039.0, 312.0, None, 1.80),
    "A100-PCIe-80GB": (80.0, 1935.0, 312.0, None, 1.50),
    "L40S-48GB": (48.0, 864.0, 362.0, 733.0, 1.20),
    "L4-24GB": (24.0, 300.0, 121.0, 242.0, 0.50),
    "RTX4090-24GB": (24.0, 1008.0, 165.0, None, 0.70),
    "MI300X-192GB": (192.0, 5300.0, 1300.0, 2615.0, 2.50),
}

GPU_ALIASES = {
    "h100": "H100-SXM-80GB",
    "h100-sxm": "H100-SXM-80GB",
    "h100-pcie": "H100-PCIe-80GB",
    "h200": "H200-SXM-141GB",
    "b200": "B200-SXM-192GB",
    "a100": "A100-SXM-80GB",
    "a100-80g": "A100-SXM-80GB",
    "l40s": "L40S-48GB",
    "l4": "L4-24GB",
    "4090": "RTX4090-24GB",
    "mi300x": "MI300X-192GB",
}

# name -> ModelSpec
MODELS = {
    "Qwen3-32B": ModelSpec("Qwen3-32B", 32.8, 64, 5120, 8, 128),
    "Qwen3-14B": ModelSpec("Qwen3-14B", 14.8, 40, 5120, 8, 128),
    "Qwen3-8B": ModelSpec("Qwen3-8B", 8.2, 36, 4096, 8, 128),
    "Qwen3-4B": ModelSpec("Qwen3-4B", 4.0, 36, 2560, 8, 128),
    "Qwen3-235B-A22B": ModelSpec(
        "Qwen3-235B-A22B", 235.0, 94, 4096, 4, 128, active_params_b=22.0, experts=128
    ),
    "Llama-3.1-8B": ModelSpec("Llama-3.1-8B", 8.03, 32, 4096, 8, 128),
    "Llama-3.1-70B": ModelSpec("Llama-3.1-70B", 70.6, 80, 8192, 8, 128),
    "Llama-3.3-70B": ModelSpec("Llama-3.3-70B", 70.6, 80, 8192, 8, 128),
    "Mistral-7B": ModelSpec("Mistral-7B", 7.24, 32, 4096, 8, 128),
    "GPT-OSS-20B": ModelSpec(
        "GPT-OSS-20B", 21.0, 24, 2880, 8, 64, active_params_b=3.6, experts=32
    ),
    "GPT-OSS-120B": ModelSpec(
        "GPT-OSS-120B", 117.0, 36, 2880, 8, 64, active_params_b=5.1, experts=128
    ),
    # Placed here so a plan can say use_mla: true and get a clear error instead
    # of a silently wrong KV number once someone adds the fields.
    "DeepSeek-V3": ModelSpec(
        "DeepSeek-V3", 671.0, 61, 7168, 128, 192, active_params_b=37.0,
        experts=256, use_mla=True,
    ),
}

MODEL_ALIASES = {
    "qwen3-32b": "Qwen3-32B",
    "qwen3-14b": "Qwen3-14B",
    "qwen3-8b": "Qwen3-8B",
    "qwen3-4b": "Qwen3-4B",
    "qwen3-235b": "Qwen3-235B-A22B",
    "qwen3-235b-a22b": "Qwen3-235B-A22B",
    "llama3.1-8b": "Llama-3.1-8B",
    "llama-3.1-8b": "Llama-3.1-8B",
    "llama3.1-70b": "Llama-3.1-70B",
    "llama-3.1-70b": "Llama-3.1-70B",
    "llama3.3-70b": "Llama-3.3-70B",
    "llama-3.3-70b": "Llama-3.3-70B",
    "mistral-7b": "Mistral-7B",
    "gpt-oss-20b": "GPT-OSS-20B",
    "gpt-oss-120b": "GPT-OSS-120B",
    "deepseek-v3": "DeepSeek-V3",
    "deepseek-v3.1": "DeepSeek-V3",
}


def _lookup(table: Dict[str, str], aliases: Dict[str, str], name: str) -> Optional[str]:
    if name in table:
        return name
    key = name.strip().lower()
    if key in aliases:
        return aliases[key]
    for candidate in table:
        if candidate.lower() == key:
            return candidate
    return None


def resolve_gpu(spec: HardwareSpec) -> HardwareSpec:
    """Fill missing hardware numbers from the catalog, keeping overrides."""
    canonical = _lookup(GPUS, GPU_ALIASES, spec.name)
    if not canonical:
        missing = [
            f
            for f in ("vram_gb", "bw_gbps", "tflops_bf16")
            if getattr(spec, f) is None
        ]
        if missing:
            raise ValueError(
                f"unknown GPU {spec.name!r} and missing {missing}; "
                f"either use one of {sorted(GPUS)} or provide them explicitly"
            )
        return spec
    vram, bw, flops_bf16, flops_fp8, price = GPUS[canonical]
    return HardwareSpec(
        name=canonical,
        count=spec.count,
        tp=spec.tp,
        vram_gb=spec.vram_gb if spec.vram_gb is not None else vram,
        bw_gbps=spec.bw_gbps if spec.bw_gbps is not None else bw,
        tflops_bf16=spec.tflops_bf16 if spec.tflops_bf16 is not None else flops_bf16,
        tflops_fp8=spec.tflops_fp8 if spec.tflops_fp8 is not None else flops_fp8,
        hourly_usd=spec.hourly_usd if spec.hourly_usd is not None else price,
    )


def resolve_model(spec: ModelSpec) -> ModelSpec:
    """Fill structural fields from the catalog when the name is known."""
    canonical = _lookup(MODELS, MODEL_ALIASES, spec.name)
    if not canonical:
        return spec
    base = MODELS[canonical]
    # Explicit plan values win; catalog only fills what the plan left at default.
    return ModelSpec(
        name=base.name,
        params_b=spec.params_b if spec.params_b else base.params_b,
        layers=spec.layers if spec.layers else base.layers,
        hidden=spec.hidden if spec.hidden else base.hidden,
        kv_heads=spec.kv_heads if spec.kv_heads else base.kv_heads,
        head_dim=spec.head_dim if spec.head_dim else base.head_dim,
        dtype=spec.dtype,
        active_params_b=spec.active_params_b or base.active_params_b,
        experts=spec.experts or base.experts,
        use_mla=spec.use_mla or base.use_mla,
    )


def list_gpus():
    return sorted(GPUS)


def list_models():
    return sorted(MODELS)
