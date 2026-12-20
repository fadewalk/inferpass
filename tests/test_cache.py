import pytest

from inferpass.estimator import estimate, sweep
from inferpass.schema import ConfigError, plan_from_dict


def raw(**overrides):
    base = {
        "model": {"name": "Qwen3-32B", "dtype": "fp8"},
        "hardware": {"name": "H100-SXM-80GB", "count": 1, "tp": 1, "hourly_usd": 3.0},
        "slo": {"ttft_ms": 800, "tpot_ms": 50},
        "workload": {"prompt_tokens": 8192, "output_tokens": 512},
    }
    base.update(overrides)
    return base


def test_plan_without_prefix_cache_has_no_cache_block():
    est = estimate(plan_from_dict(raw()))
    assert est.prefix_cache is None
    assert est.to_dict()["prefix_cache"] is None


def test_hit_rate_scales_prefill_and_raises_capacity():
    plain = estimate(plan_from_dict(raw()))
    cached = estimate(
        plan_from_dict(raw(prefix_cache={"hit_rate": 0.85, "working_set_tokens": 120000}))
    )
    # both MLP and attention terms scale with the uncached suffix
    assert cached.ttft_base_ms == pytest.approx(plain.ttft_base_ms * 0.15, rel=1e-6)
    assert cached.max_seqs_by_memory > plain.max_seqs_by_memory
    assert cached.goodput_req_s > plain.goodput_req_s
    info = cached.prefix_cache
    assert info["declared_hit_rate"] == 0.85
    assert info["effective_hit_rate"] == 0.85
    assert info["fits"] is True
    assert info["uncached_prompt_tokens"] == pytest.approx(8192 * 0.15)


def test_working_set_larger_than_pool_is_a_cliff():
    plain = estimate(plan_from_dict(raw()))
    est = estimate(
        plan_from_dict(raw(prefix_cache={"hit_rate": 0.85, "working_set_tokens": 1000000}))
    )
    info = est.prefix_cache
    assert info["declared_hit_rate"] == 0.85
    assert info["effective_hit_rate"] == 0.0
    assert info["fits"] is False
    # the estimate falls back to the cold-prefill numbers
    assert est.ttft_base_ms == pytest.approx(plain.ttft_base_ms)
    assert est.max_seqs_by_memory == plain.max_seqs_by_memory
    assert any("prefix cache cliff" in n for n in est.notes)


def test_working_set_within_pool_reserves_kv_room():
    est = estimate(
        plan_from_dict(raw(prefix_cache={"hit_rate": 0.5, "working_set_tokens": 120000}))
    )
    pool = est.prefix_cache["kv_pool_tokens"]
    expected = int((pool - 120000) / (8192 * 0.5 + 512))
    assert est.max_seqs_by_memory == expected


def test_hit_rate_without_working_set_is_flagged():
    est = estimate(plan_from_dict(raw(prefix_cache={"hit_rate": 0.5})))
    assert est.prefix_cache["fits"] is None
    assert any("working_set_tokens is not set" in n for n in est.notes)


def test_zero_hit_rate_keeps_original_accounting():
    plain = estimate(plan_from_dict(raw()))
    est = estimate(plan_from_dict(raw(prefix_cache={"hit_rate": 0.0})))
    assert est.max_seqs_by_memory == plain.max_seqs_by_memory
    assert est.ttft_base_ms == pytest.approx(plain.ttft_base_ms)
    assert est.prefix_cache["effective_hit_rate"] == 0.0


def test_sweep_carries_prefix_cache():
    plan = plan_from_dict(raw(prefix_cache={"hit_rate": 0.5, "working_set_tokens": 100000}))
    results = sweep(plan)
    assert results
    assert all(r.prefix_cache is not None for r in results)


@pytest.mark.parametrize(
    "pc, message",
    [
        ({"hit_rate": 1.0}, r"hit_rate must be in \[0, 1\)"),
        ({"hit_rate": -0.1}, r"hit_rate must be in \[0, 1\)"),
        ({"hit_rate": 0.5, "working_set_tokens": 0}, "working_set_tokens must be >= 1"),
        ({}, "hit_rate is required"),
    ],
)
def test_invalid_prefix_cache_is_rejected(pc, message):
    with pytest.raises(ConfigError, match=message):
        plan_from_dict(raw(prefix_cache=pc))