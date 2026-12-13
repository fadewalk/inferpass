"""Tests that pin the corrections made during the 0.2 review.

Each one corresponds to a documented claim in docs/REFERENCES.md or a bug that
produced a wrong number before it was fixed. If one of these fails, the tool is
lying about something.
"""

import pytest

from inferpass.gate import compare
from inferpass.bench import BenchResult
from inferpass.schema import ConfigError, plan_from_dict


def raw(**overrides):
    base = {
        "model": {"name": "Qwen3-32B", "dtype": "fp8"},
        "hardware": {"name": "H100-SXM-80GB", "count": 1, "tp": 1, "hourly_usd": 3.0},
        "slo": {"ttft_ms": 800, "tpot_ms": 50},
        "workload": {"prompt_tokens": 1024, "output_tokens": 512},
    }
    base.update(overrides)
    return base


def test_fp8_halves_prefill_time_against_bf16():
    """H100 has an FP8 pipe at 2x the BF16 rate, so prefill must halve.

    Before 0.2 the estimator reused the BF16 peak for FP8 models, doubling TTFT.
    """
    bf16 = plan_from_dict(raw(model={"name": "Qwen3-32B", "dtype": "bf16"}))
    fp8 = plan_from_dict(raw(model={"name": "Qwen3-32B", "dtype": "fp8"}))
    from inferpass.estimator import estimate

    ratio = estimate(fp8).ttft_base_ms / estimate(bf16).ttft_base_ms
    assert ratio == pytest.approx(0.5, rel=0.02)


def test_gpu_without_fp8_pipe_does_not_gain_speed_and_says_so():
    """A100 has no FP8 tensor cores: FP8 must not be modelled as 2x faster."""
    from inferpass.estimator import estimate

    hw = {"name": "A100-SXM-80GB", "count": 1, "tp": 1, "hourly_usd": 1.8}
    bf16 = estimate(plan_from_dict(raw(model={"name": "Qwen3-32B", "dtype": "bf16"}, hardware=hw)))
    fp8 = estimate(plan_from_dict(raw(model={"name": "Qwen3-32B", "dtype": "fp8"}, hardware=hw)))
    assert fp8.ttft_base_ms == pytest.approx(bf16.ttft_base_ms, rel=1e-6)
    assert any("no native FP8" in note for note in fp8.notes)


def test_cost_basis_charges_the_gpus_in_use_not_the_whole_node():
    """Sweeping TP on one 8-GPU node used to price every row at 8 GPUs.

    That made wide TP look artificially cheap, because a 2-GPU shard was billed
    like an 8-GPU node.
    """
    from inferpass.estimator import estimate

    hw = {"name": "H100-SXM-80GB", "count": 8, "tp": 2, "hourly_usd": 3.0}
    by_tp = estimate(plan_from_dict(raw(hardware=hw)))
    assert by_tp.billed_gpus == 2
    assert by_tp.hourly_cost_usd == pytest.approx(6.0)

    by_node = estimate(
        plan_from_dict(raw(hardware=hw, options={"cost_basis": "count"}))
    )
    assert by_node.billed_gpus == 8
    assert by_node.hourly_cost_usd == pytest.approx(24.0)
    # Two shards, one node: the token cost must be 4x, not identical.
    assert by_node.cost_per_million_output_tokens / by_tp.cost_per_million_output_tokens == pytest.approx(4.0, rel=0.01)


def test_infeasible_slo_reports_zero_goodput_and_no_cost():
    """Goodput counts SLO-compliant requests (DistServe, NVIDIA AIPerf).

    When no request can meet the SLO, goodput is 0 and a $/M-token figure is
    undefined. The old code emitted throughput at concurrency 1 instead.
    """
    from inferpass.estimator import estimate

    est = estimate(
        plan_from_dict(raw(slo={"ttft_ms": 1, "tpot_ms": 1}))
    )
    assert est.bottleneck == "infeasible_slo"
    assert est.goodput_req_s == 0.0
    assert est.goodput_output_tokens_s == 0.0
    assert est.cost_per_million_output_tokens is None
    assert est.cost_per_million_total_tokens is None


def test_long_context_pays_for_attention_flops():
    """Prefill is not linear in prompt length: attention adds an n^2 term."""
    from inferpass.estimator import estimate

    short = estimate(plan_from_dict(raw(workload={"prompt_tokens": 1024, "output_tokens": 512})))
    long = estimate(plan_from_dict(raw(workload={"prompt_tokens": 8192, "output_tokens": 512})))
    ratio = long.ttft_base_ms / short.ttft_base_ms
    assert ratio > 8.0, f"expected super-linear growth, got {ratio:.2f}x for 8x tokens"
    assert any("attention is" in note for note in long.notes)


@pytest.mark.parametrize(
    "bad, field",
    [
        ({"slo": {"ttft_ms": -1, "tpot_ms": 50}}, "slo.ttft_ms"),
        ({"slo": {"ttft_ms": 800, "tpot_ms": 0}}, "slo.tpot_ms"),
        ({"workload": {"prompt_tokens": 0, "output_tokens": 512}}, "workload.prompt_tokens"),
        ({"hardware": {"name": "H100-SXM-80GB", "count": 2, "tp": 4}}, "hardware.tp"),
        ({"options": {"cost_basis": "node"}}, "options.cost_basis"),
        ({"options": {"gpu_mem_util": 1.5}}, "options.gpu_mem_util"),
    ],
)
def test_invalid_plan_is_rejected_with_the_field_name(bad, field):
    with pytest.raises(ConfigError, match=field.replace(".", r"\.")):
        plan_from_dict(raw(**bad))


def test_mla_models_are_refused_instead_of_silently_wrong():
    """DeepSeek stores one latent per token, not K and V; refuse rather than lie."""
    with pytest.raises(ConfigError, match="MLA"):
        plan_from_dict(
            raw(model={"name": "DeepSeek-V3", "dtype": "fp8"})
        )


def _bench(**kwargs):
    result = BenchResult(source_file="x.json")
    for key, value in kwargs.items():
        setattr(result, key, value)
    return result


def test_throughput_drop_fails_even_without_raw_samples():
    """The 2x fallback has to work when the benchmark has no per-request arrays."""
    base = _bench(output_throughput=8000.0, ttft_p95_ms=400.0)
    cand = _bench(output_throughput=6000.0, ttft_p95_ms=400.0)  # -25%
    result = compare(base, cand)
    assert result.verdict == "FAIL"
    assert result.exit_code == 1


def test_bootstrap_ci_is_computed_on_p95_not_the_mean():
    """A shifted tail must produce a positive CI even if the mean is stable."""
    base = [100.0] * 95 + [200.0] * 5
    cand = [100.0] * 80 + [400.0] * 20  # p95 moves from 100 to 400
    from inferpass.gate import _bootstrap_delta_ci

    ci = _bootstrap_delta_ci(base, cand)
    assert ci is not None
    assert ci[0] > 0, f"p95 CI should exclude zero, got {ci}"
