"""Roofline-style capacity, goodput and cost estimation.

This is deliberately a *first-pass* model, not a simulator. It answers the
question a capacity review actually asks: given this model, this GPU, this
workload and this SLO, roughly how many concurrent requests fit, what goodput
does that produce, and what does a million tokens cost?

The two regimes that matter:

* prefill is compute bound  -> TTFT  ~ 2 * active_params * prompt / FLOPS
* decode  is bandwidth bound -> TPOT ~ bytes_read_per_step / HBM_bandwidth

Both are scaled by efficiency factors that should be calibrated against
measured runs (see `inferpass gate`). Treat the output as a hypothesis with a
wide error bar, then let benchmarks narrow it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .catalog import resolve_gpu, resolve_model
from .schema import HardwareSpec, ModelSpec, Plan

GIB = 1024.0 ** 3


@dataclass
class Estimate:
    model: str
    gpu: str
    tp: int
    dtype: str

    weight_gb_per_gpu: float
    kv_bytes_per_token: float
    kv_pool_gb_per_gpu: float
    max_tokens_in_kv: int
    max_seqs_by_memory: int

    ttft_base_ms: float
    max_concurrency: int
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float

    goodput_req_s: float
    goodput_output_tokens_s: float
    goodput_total_tokens_s: float

    hourly_cost_usd: float
    cost_per_million_output_tokens: float
    cost_per_million_total_tokens: float

    bottleneck: str
    headroom_vs_target: Optional[float]
    fits: bool
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "gpu": self.gpu,
            "tp": self.tp,
            "dtype": self.dtype,
            "memory": {
                "weight_gb_per_gpu": round(self.weight_gb_per_gpu, 2),
                "kv_bytes_per_token": round(self.kv_bytes_per_token, 1),
                "kv_pool_gb_per_gpu": round(self.kv_pool_gb_per_gpu, 2),
                "max_tokens_in_kv": self.max_tokens_in_kv,
                "max_seqs_by_memory": self.max_seqs_by_memory,
            },
            "latency": {
                "ttft_base_ms": round(self.ttft_base_ms, 1),
                "ttft_ms": round(self.ttft_ms, 1),
                "tpot_ms": round(self.tpot_ms, 2),
                "e2e_ms": round(self.e2e_ms, 1),
            },
            "capacity": {
                "max_concurrency": self.max_concurrency,
                "goodput_req_s": round(self.goodput_req_s, 3),
                "goodput_output_tokens_s": round(self.goodput_output_tokens_s, 1),
                "goodput_total_tokens_s": round(self.goodput_total_tokens_s, 1),
            },
            "cost": {
                "hourly_cost_usd": round(self.hourly_cost_usd, 2),
                "usd_per_million_output_tokens": round(
                    self.cost_per_million_output_tokens, 4
                ),
                "usd_per_million_total_tokens": round(
                    self.cost_per_million_total_tokens, 4
                ),
            },
            "diagnosis": {
                "bottleneck": self.bottleneck,
                "headroom_vs_target": (
                    round(self.headroom_vs_target, 3)
                    if self.headroom_vs_target is not None
                    else None
                ),
                "fits": self.fits,
                "notes": self.notes,
            },
        }


def _effective_hardware(plan: Plan) -> HardwareSpec:
    hw = resolve_gpu(plan.hardware)
    if hw.tp < 1:
        raise ValueError("hardware.tp must be >= 1")
    if hw.tp > hw.count:
        raise ValueError(
            f"hardware.tp={hw.tp} exceeds hardware.count={hw.count}; "
            "TP shards must live on distinct GPUs"
        )
    return hw


def estimate(plan: Plan) -> Estimate:
    model: ModelSpec = resolve_model(plan.model)
    hw = _effective_hardware(plan)
    opt = plan.options
    slo = plan.slo
    wl = plan.workload

    tp = hw.tp
    vram_bytes = (hw.vram_gb or 0) * GIB
    bw_bytes_s = (hw.bw_gbps or 0) * 1e9
    flops = (hw.tflops_bf16 or 0) * 1e12
    if vram_bytes <= 0 or bw_bytes_s <= 0 or flops <= 0:
        raise ValueError("hardware is missing vram_gb / bw_gbps / tflops_bf16")
    if not hw.hourly_usd:
        raise ValueError(
            "hardware.hourly_usd is required for cost output "
            "(reference rates exist in the catalog, override them for your contract)"
        )

    # --- memory -----------------------------------------------------------
    weight_per_gpu = model.weight_bytes / tp
    overhead = opt.overhead_gb * GIB
    usable = vram_bytes * opt.gpu_mem_util - weight_per_gpu - overhead
    kv_per_token = model.kv_bytes_per_token
    notes: List[str] = []

    fits = usable > 0
    if not fits:
        min_tp = math.ceil(
            model.weight_bytes
            / max(1.0, vram_bytes * opt.gpu_mem_util - overhead)
        )
        raise ValueError(
            f"{model.name} ({model.dtype}) does not fit on {hw.name} with tp={tp}: "
            f"weights alone need {model.weight_bytes / GIB:.1f} GiB per shard. "
            f"Try tp>={min_tp}."
        )

    kv_pool_per_gpu_gb = usable / GIB
    max_tokens_in_kv = int(usable / kv_per_token)
    max_seqs_by_memory = int(
        max_tokens_in_kv * opt.kv_watermark / max(1, wl.total_tokens)
    )

    # --- prefill (TTFT) ---------------------------------------------------
    # 2 FLOPs per active parameter per token, forward pass only.
    prefill_flops = 2.0 * model.effective_params_b * 1e9 * wl.prompt_tokens
    prefill_seconds = prefill_flops / (flops * tp * opt.prefill_efficiency)
    ttft_base_ms = prefill_seconds * 1000.0

    # --- decode (TPOT) ----------------------------------------------------
    # Average context held during generation: prompt plus half the output.
    avg_context = wl.prompt_tokens + wl.output_tokens / 2.0
    bw_eff = bw_bytes_s * opt.decode_efficiency

    def tpot_ms_at(c: int) -> float:
        bytes_per_step = weight_per_gpu + c * kv_per_token * avg_context / tp
        return bytes_per_step / bw_eff * 1000.0

    def ttft_ms_at(c: int) -> float:
        # Empirical queueing term: each 8 in-flight requests adds `queue_factor`
        # of the base prefill time. Calibrate this with a real sweep.
        return ttft_base_ms * (1.0 + opt.queue_factor * (c - 1) / 8.0)

    # --- solve each constraint analytically, then take the binding one -----
    # TTFT: base * (1 + q * (c - 1) / 8) <= slo
    ttft_cap = 1.0 + 8.0 / max(opt.queue_factor, 1e-9) * (
        slo.ttft_ms / max(ttft_base_ms, 1e-9) - 1.0
    )
    # TPOT: (W_gpu + c * kv * ctx / tp) / bw_eff <= slo
    tpot_cap = (
        (slo.tpot_ms / 1000.0 * bw_eff - weight_per_gpu)
        * tp
        / max(kv_per_token * avg_context, 1e-9)
    )

    limits = {
        "kv_memory": float(max_seqs_by_memory),
        "max_num_seqs_cap": float(opt.max_num_seqs),
        "ttft_slo": math.floor(max(ttft_cap, 0.0)),
        "tpot_slo": math.floor(max(tpot_cap, 0.0)),
    }
    bottleneck = min(limits, key=lambda k: limits[k])
    best = int(max(0, min(limits.values())))

    if best <= 0:
        # Even a single request misses the SLO; report it honestly at c=1.
        best = 1
        notes.append(
            "SLO is not met even at concurrency 1: the target is infeasible on "
            "this hardware/model/precision combination."
        )
        bottleneck = "infeasible_slo"

    best_ttft = ttft_ms_at(best)
    best_tpot = tpot_ms_at(best)

    if bottleneck == "max_num_seqs_cap":
        notes.append(
            f"capacity is capped by options.max_num_seqs={opt.max_num_seqs}, "
            "not by hardware; raise it carefully and re-check TPOT."
        )
    elif bottleneck == "kv_memory":
        notes.append(
            "KV cache / VRAM is the binding constraint. More concurrency "
            "needs a smaller KV footprint (FP8 KV, shorter context, GQA) or more GPUs."
        )
    elif bottleneck == "tpot_slo":
        notes.append(
            "Decode bandwidth is the binding constraint: the next request would "
            "push TPOT past SLO. Levers: higher TP, FP8/NVFP4 weights, or a looser TPOT SLO."
        )
    elif bottleneck == "ttft_slo":
        notes.append(
            "Prefill compute is the binding constraint: queueing pushes TTFT past "
            "SLO. Levers: chunked prefill, prefix caching, more TP, or a looser TTFT SLO."
        )

    # --- goodput and cost -------------------------------------------------
    e2e_ms = best_ttft + best_tpot * wl.output_tokens
    e2e_s = max(e2e_ms / 1000.0, 1e-9)
    goodput_req_s = best / e2e_s
    goodput_out_s = goodput_req_s * wl.output_tokens
    goodput_total_s = goodput_req_s * wl.total_tokens

    hourly = hw.hourly_usd * hw.count
    cost_m_out = hourly * 1e6 / max(goodput_out_s * 3600.0, 1e-9)
    cost_m_total = hourly * 1e6 / max(goodput_total_s * 3600.0, 1e-9)

    headroom = None
    if wl.target_qps:
        headroom = goodput_req_s / wl.target_qps - 1.0
        if headroom < 0:
            notes.append(
                f"target of {wl.target_qps} req/s is NOT reachable: "
                f"shortfall {abs(headroom) * 100:.0f}%."
            )

    if model.dtype in ("fp16", "bf16"):
        notes.append(
            "Weights are 16-bit. FP8 typically cuts weight and KV bytes in half "
            "and is the cheapest capacity win on Hopper/Blackwell if accuracy allows."
        )
    if model.effective_params_b < model.params_b * 0.5:
        notes.append(
            f"MoE detected: {model.effective_params_b:.1f}B active of "
            f"{model.params_b:.1f}B total. Compute uses active params, but VRAM "
            "must hold all experts."
        )
    notes.append(
        "Estimate only. Calibrate decode_efficiency / prefill_efficiency / "
        "queue_factor against a measured run before using these numbers for procurement."
    )

    return Estimate(
        model=model.name,
        gpu=hw.name,
        tp=tp,
        dtype=model.dtype,
        weight_gb_per_gpu=weight_per_gpu / GIB,
        kv_bytes_per_token=kv_per_token,
        kv_pool_gb_per_gpu=kv_pool_per_gpu_gb,
        max_tokens_in_kv=max_tokens_in_kv,
        max_seqs_by_memory=max_seqs_by_memory,
        ttft_base_ms=ttft_base_ms,
        max_concurrency=best,
        ttft_ms=best_ttft,
        tpot_ms=best_tpot,
        e2e_ms=e2e_ms,
        goodput_req_s=goodput_req_s,
        goodput_output_tokens_s=goodput_out_s,
        goodput_total_tokens_s=goodput_total_s,
        hourly_cost_usd=hourly,
        cost_per_million_output_tokens=cost_m_out,
        cost_per_million_total_tokens=cost_m_total,
        bottleneck=bottleneck,
        headroom_vs_target=headroom,
        fits=fits,
        notes=notes,
    )


def sweep(plan: Plan, tps: Optional[List[int]] = None) -> List[Estimate]:
    """Compare precision/TP combinations and return them best-cost first."""
    from dataclasses import replace

    dtypes = ["bf16", "fp8"]
    if plan.model.dtype not in dtypes:
        dtypes.insert(0, plan.model.dtype)
    if tps is None:
        tps = sorted({1, 2, 4, 8} & set(range(1, plan.hardware.count + 1)))
        if not tps:
            tps = [plan.hardware.tp]

    results: List[Estimate] = []
    for dtype in dtypes:
        for tp in tps:
            variant = Plan(
                model=replace(plan.model, dtype=dtype),
                hardware=replace(plan.hardware, tp=tp),
                slo=plan.slo,
                workload=plan.workload,
                options=plan.options,
                source=plan.source,
            )
            try:
                results.append(estimate(variant))
            except ValueError:
                continue
    results.sort(key=lambda e: e.cost_per_million_output_tokens)
    return results
