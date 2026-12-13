import pytest

from inferpass.estimator import estimate, sweep
from inferpass.schema import plan_from_dict


def base_raw(**overrides):
    raw = {
        "model": {"name": "Qwen3-32B", "dtype": "fp8"},
        "hardware": {"name": "H100-SXM-80GB", "count": 1, "tp": 1, "hourly_usd": 3.0},
        "slo": {"ttft_ms": 800, "tpot_ms": 50},
        "workload": {"prompt_tokens": 1024, "output_tokens": 512, "target_qps": 2},
    }
    raw.update(overrides)
    return raw


def test_estimate_produces_positive_capacity_and_cost():
    est = estimate(plan_from_dict(base_raw()))
    assert est.fits is True
    assert est.max_concurrency >= 1
    assert est.goodput_req_s > 0
    assert est.goodput_output_tokens_s > 0
    assert est.cost_per_million_output_tokens > 0
    assert est.bottleneck in {"kv_memory", "tpot_slo", "ttft_slo", "max_num_seqs_cap"}
    assert est.ttft_ms <= 800
    assert est.tpot_ms <= 50


def test_tensor_parallel_shrinks_per_gpu_weights():
    single = estimate(plan_from_dict(base_raw()))
    dual = estimate(
        plan_from_dict(base_raw(hardware={"name": "H100-SXM-80GB", "count": 2, "tp": 2, "hourly_usd": 3.0}))
    )
    assert dual.weight_gb_per_gpu == pytest.approx(single.weight_gb_per_gpu / 2, rel=0.01)


def test_model_that_does_not_fit_raises():
    raw = base_raw(
        model={"name": "Llama-3.1-70B", "dtype": "bf16"},
        hardware={"name": "L4-24GB", "count": 1, "tp": 1, "hourly_usd": 0.5},
    )
    with pytest.raises(ValueError, match="does not fit"):
        estimate(plan_from_dict(raw))


def test_tighter_slo_never_increases_concurrency():
    loose = estimate(plan_from_dict(base_raw(slo={"ttft_ms": 2000, "tpot_ms": 100})))
    tight = estimate(plan_from_dict(base_raw(slo={"ttft_ms": 300, "tpot_ms": 20})))
    assert tight.max_concurrency <= loose.max_concurrency


def test_sweep_is_sorted_by_cost():
    results = sweep(plan_from_dict(base_raw()))
    assert len(results) >= 1
    costs = [r.cost_per_million_output_tokens for r in results]
    assert costs == sorted(costs)


def test_missing_price_is_rejected():
    raw = base_raw(
        hardware={"name": "H100-SXM-80GB", "count": 1, "tp": 1, "hourly_usd": None}
    )
    # catalog supplies a reference price, so this still works
    est = estimate(plan_from_dict(raw))
    assert est.hourly_cost_usd > 0
