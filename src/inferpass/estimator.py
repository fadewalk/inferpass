"""Roofline-style capacity, goodput and cost estimation.

This is deliberately a *first-pass* model, not a simulator. It answers the
question a capacity review actually asks: given this model, this GPU, this
workload and this SLO, roughly how many concurrent requests fit, what goodput
does that produce, and what does a million tokens cost?

The model follows the roofline idea (Williams, Waterman & Patterson, CACM 2009):
each phase is bounded by whichever roof it hits first.

* prefill is compute bound  -> TTFT ~ 2 * active_params * prompt / peak_flops
* decode  is bandwidth bound -> TPOT ~ bytes_read_per_step / HBM_bandwidth

Both are scaled by efficiency factors that must be calibrated against measured
runs (see `inferpass gate`). Every formula, every constant and every known
failure mode is documented in docs/REFERENCES.md and docs/DESIGN.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional

from .catalog import resolve_gpu, resolve_model
from .schema import FP8_FAMILY, HardwareSpec, ModelSpec, Plan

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
    billed_gpus: int
    # None when the SLO cannot be met at all: no SLO-compliant work is produced,
    # so a $/M-token number would be meaningless rather than infinite.
    cost_per_million_output_tokens: Optional[float]
    cost_per_million_total_tokens: Optional[float]

    bottleneck: str
    headroom_vs_target: Optional[float]
    fits: bool
    notes: List[str] = field(default_factory=list)
    prefix_cache: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        def money(value: Optional[float]) -> Optional[float]:
            return None if value is None else round(value, 4)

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
            "prefix_cache": self.prefix_cache,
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
                "billed_gpus": self.billed_gpus,
                "usd_per_million_output_tokens": money(
                    self.cost_per_million_output_tokens
                ),
                "usd_per_million_total_tokens": money(
                    self.cost_per_million_total_tokens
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


def peak_flops(hw: HardwareSpec, dtype: str) -> tuple:
    """Dense tensor-core FLOPs/s for this dtype, plus a note when guessed.

    FP8 executes on the FP8 pipe when the part has one. Ampere and consumer Ada
    do not; there the FP8 weights are dequantized and run at the BF16 rate, so
    using the BF16 number is the honest answer rather than a 2x fantasy.
    """
    key = dtype.lower()
    bf16 = (hw.tflops_bf16 or 0.0) * 1e12
    fp8 = (hw.tflops_fp8 or 0.0) * 1e12
    if key in FP8_FAMILY:
        if fp8 > 0:
            return fp8, None
        if bf16 > 0:
            return bf16, (
                f"{hw.name} has no native FP8 tensor cores; treating {dtype} as "
                "running at the BF16 rate. Expect no prefill speedup from precision."
            )
    if bf16 <= 0:
        raise ValueError(
            "hardware is missing tflops_bf16 / tflops_fp8; provide it or pick a "
            "catalog GPU"
        )
    return bf16, None


def estimate(plan: Plan) -> Estimate:
    model: ModelSpec = resolve_model(plan.model)
    hw = _effective_hardware(plan)
    opt = plan.options
    slo = plan.slo
    wl = plan.workload
    notes: List[str] = []

    tp = hw.tp
    vram_bytes = (hw.vram_gb or 0) * GIB
    bw_bytes_s = (hw.bw_gbps or 0) * 1e9
    if vram_bytes <= 0 or bw_bytes_s <= 0:
        raise ValueError("hardware is missing vram_gb / bw_gbps")
    flops, flops_note = peak_flops(hw, model.dtype)
    if flops_note:
        notes.append(flops_note)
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
    pool_tokens = int(max_tokens_in_kv * opt.kv_watermark)

    # --- prefix cache -----------------------------------------------------
    # A declared hit rate is only sustainable if the shared prefixes stay
    # resident in the KV pool. When the working set is larger than the pool the
    # cache does not degrade gracefully: hit rate collapses and TTFT goes back
    # to a cold prefill (AWS, 2026-12). We take the conservative bound h = 0
    # rather than guessing at the cliff edge.
    pc = plan.prefix_cache
    cache_info: Optional[Dict[str, Any]] = None
    effective_hit_rate = 0.0
    cliff = False
    if pc is not None:
        ws = pc.working_set_tokens
        fits_ws: Optional[bool] = None if ws is None else ws <= pool_tokens
        cliff = fits_ws is False and pc.hit_rate > 0
        effective_hit_rate = 0.0 if cliff else pc.hit_rate
        cache_info = {
            "declared_hit_rate": round(pc.hit_rate, 4),
            "effective_hit_rate": round(effective_hit_rate, 4),
            "working_set_tokens": ws,
            "kv_pool_tokens": pool_tokens,
            "uncached_prompt_tokens": round(
                wl.prompt_tokens * (1.0 - effective_hit_rate), 1
            ),
            "fits": fits_ws,
        }
        if cliff:
            notes.append(
                f"prefix cache cliff: the declared working set of {ws:,} tokens "
                f"exceeds the {pool_tokens:,}-token KV pool (watermark "
                f"{opt.kv_watermark:.0%}), so shared prefixes cannot stay resident. "
                f"Estimated at hit_rate=0 (cold prefill); the declared "
                f"{pc.hit_rate:.0%} hit rate is not sustainable here."
            )
        elif ws is None and pc.hit_rate > 0:
            notes.append(
                f"prefix cache: hit_rate {pc.hit_rate:.0%} taken as declared; "
                "working_set_tokens is not set, so whether the KV pool can hold "
                "the shared prefixes is not checked."
            )

    # Peak-footprint accounting: every sequence is assumed to hold its full
    # prompt+output in the cache at once. With a prefix cache that fits, the
    # shared working set is counted once and each sequence only pays for its
    # uncached suffix plus its output. Conservative by design (see DESIGN.md).
    cache_applies = cache_info is not None and not cliff and effective_hit_rate > 0
    if cache_applies:
        free_tokens = max(0.0, pool_tokens - (pc.working_set_tokens or 0))
        per_seq = cache_info["uncached_prompt_tokens"] + wl.output_tokens
        max_seqs_by_memory = int(free_tokens / max(1.0, per_seq))
        if max_seqs_by_memory == 0:
            notes.append(
                "the prefix working set leaves no KV room for even one request "
                "at this output length; lower working_set_tokens, raise "
                "kv_watermark/VRAM, or plan without prefix_cache."
            )
    else:
        max_seqs_by_memory = int(pool_tokens / max(1, wl.total_tokens))

    # --- prefill (TTFT) ---------------------------------------------------
    # 2 FLOPs per active parameter per token, plus attention's quadratic term:
    # per layer, Q@K^T and score@V cost 2 * 2 * n^2 * head_dim * heads, which
    # collapses to 4 * n^2 * hidden. Small at 1k tokens, material past 8k.
    # Cached prompt tokens skip prefill entirely; the uncached suffix still
    # attends to the whole context n (the cached KV is read, not recomputed).
    uncached_prompt = wl.prompt_tokens * (1.0 - effective_hit_rate)
    mlp_flops = 2.0 * model.effective_params_b * 1e9 * uncached_prompt
    attention_flops = 4.0 * model.layers * wl.prompt_tokens * uncached_prompt * model.hidden
    prefill_flops = mlp_flops + attention_flops
    prefill_seconds = prefill_flops / (flops * tp * opt.prefill_efficiency)
    ttft_base_ms = prefill_seconds * 1000.0

    attention_share = attention_flops / prefill_flops if prefill_flops else 0.0
    if attention_share > 0.10:
        notes.append(
            f"attention is {attention_share:.0%} of prefill FLOPs at "
            f"{wl.prompt_tokens:,} prompt tokens; long-context runs are dominated "
            "by it, so chunked prefill and prefix caching matter more than TP here."
        )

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
    infeasible = best <= 0

    if infeasible:
        # Even a single request misses the SLO. Report it honestly at c=1, but
        # goodput is zero by definition: no SLO-compliant work is produced.
        best = 1
        bottleneck = "infeasible_slo"
        notes.append(
            "SLO is not met even at concurrency 1: the target is infeasible on "
            "this hardware/model/precision combination."
        )
    elif bottleneck == "max_num_seqs_cap":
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

    best_ttft = ttft_ms_at(best)
    best_tpot = tpot_ms_at(best)

    # --- goodput and cost -------------------------------------------------
    e2e_ms = best_ttft + best_tpot * wl.output_tokens
    if infeasible:
        # DistServe / NVIDIA AIPerf definition: goodput counts only requests
        # that meet every SLO. None do, so it is zero, not "throughput at c=1".
        goodput_req_s = 0.0
        goodput_out_s = 0.0
        goodput_total_s = 0.0
    else:
        e2e_s = max(e2e_ms / 1000.0, 1e-9)
        goodput_req_s = best / e2e_s
        goodput_out_s = goodput_req_s * wl.output_tokens
        goodput_total_s = goodput_req_s * wl.total_tokens

    billed_gpus = tp if opt.cost_basis == "tp" else hw.count
    hourly = hw.hourly_usd * billed_gpus
    if infeasible or goodput_out_s <= 0.0:
        cost_m_out: Optional[float] = None
        cost_m_total: Optional[float] = None
    else:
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

    if opt.cost_basis == "tp" and billed_gpus < hw.count:
        notes.append(
            f"cost is charged for {billed_gpus} GPU(s) (cost_basis=tp); the node has "
            f"{hw.count}. If the remaining {hw.count - billed_gpus} cannot serve "
            "another replica, use cost_basis: count."
        )
    if model.dtype in ("fp16", "bf16") and (hw.tflops_fp8 or 0) > 0:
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
        billed_gpus=billed_gpus,
        cost_per_million_output_tokens=cost_m_out,
        cost_per_million_total_tokens=cost_m_total,
        bottleneck=bottleneck,
        headroom_vs_target=headroom,
        fits=fits,
        notes=notes,
        prefix_cache=cache_info,
    )


def _cost_key(est: Estimate) -> float:
    value = est.cost_per_million_output_tokens
    return float("inf") if value is None else value


def sweep(plan: Plan, tps: Optional[List[int]] = None) -> List[Estimate]:
    """Compare precision/TP combinations and return them best-cost first."""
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
                prefix_cache=plan.prefix_cache,
                source=plan.source,
            )
            try:
                results.append(estimate(variant))
            except ValueError:
                continue
    results.sort(key=_cost_key)
    return results
