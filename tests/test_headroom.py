"""Tests for the live headroom estimate.

The formula is one line; the cases that matter are the ones where a naive
version would answer confidently with no information — an idle service, a
missing gauge, or a queue that has already formed.
"""

from pathlib import Path

import pytest
import yaml

from inferpass import metrics
from inferpass.estimator import estimate
from inferpass.headroom import compute, exit_code, saturation_eta
from inferpass.schema import plan_from_dict

PLAN_PATH = Path(__file__).resolve().parents[1] / "examples" / "qwen3-32b-h100.yaml"


def loaded():
    plan = plan_from_dict(yaml.safe_load(PLAN_PATH.read_text(encoding="utf-8")))
    return plan, estimate(plan)


def snap(kv=0.83, running=165, waiting=0, drop_kv=False):
    lines = []
    if not drop_kv:
        lines.append(f'vllm:kv_cache_usage_perc{{model_name="m"}} {kv}')
    lines.append(f'vllm:num_requests_running{{model_name="m"}} {running}')
    lines.append(f'vllm:num_requests_waiting{{model_name="m"}} {waiting}')
    return metrics.parse("\n".join(lines))


def test_without_a_snapshot_only_the_plan_capacity_is_known():
    plan, est = loaded()
    result = compute(plan, est)
    assert result.verdict == "unknown"
    assert result.max_concurrency == est.max_concurrency
    assert result.kv_usage is None
    assert any("plan's capacity" in note for note in result.notes)


def test_room_is_the_ratio_to_the_watermark():
    plan, est = loaded()
    result = compute(plan, est, snap(), "snap.txt")
    expected_slots = 165 * (0.95 - 0.83) / 0.83
    assert result.slots == pytest.approx(expected_slots, rel=1e-6)
    assert result.headroom_pct == pytest.approx(expected_slots / 165 * 100, rel=1e-6)
    assert result.headroom_pct < 25
    assert result.verdict == "tight"
    assert exit_code(result) == 0
    assert exit_code(result, fail_on_tight=True) == 1


def test_a_light_service_has_room():
    plan, est = loaded()
    result = compute(plan, est, snap(kv=0.40, running=100), "snap.txt")
    assert result.slots == pytest.approx(137.5)
    assert result.headroom_pct > 100
    assert result.verdict == "ok"


def test_a_queue_overrides_the_kv_number():
    # KV says 30% but requests are already waiting: the queue formed first.
    plan, est = loaded()
    result = compute(plan, est, snap(kv=0.60, running=120, waiting=4), "snap.txt")
    assert result.verdict == "saturated"
    assert exit_code(result) == 1
    assert any("waiting" in note for note in result.notes)


def test_kv_at_the_watermark_is_saturated():
    plan, est = loaded()
    result = compute(plan, est, snap(kv=0.96, running=200), "snap.txt")
    assert result.verdict == "saturated"
    assert result.slots <= 0


def test_idle_is_unknown_not_infinite():
    plan, est = loaded()
    result = compute(plan, est, snap(kv=0.0, running=0), "snap.txt")
    assert result.verdict == "unknown"
    assert result.slots is None
    assert any("idle" in note for note in result.notes)


def test_missing_kv_gauge_is_unknown():
    plan, est = loaded()
    result = compute(plan, est, snap(drop_kv=True), "snap.txt")
    assert result.verdict == "unknown"
    assert any("KV-cache" in note for note in result.notes)


def test_a_footprint_far_from_the_plan_is_called_out():
    plan, est = loaded()
    result = compute(plan, est, snap(kv=0.30, running=5), "snap.txt")
    assert any("differs from the plan" in note for note in result.notes)


def test_eta_is_linear_and_refuses_to_guess_when_saturated():
    plan, est = loaded()
    result = compute(plan, est, snap(), "snap.txt")
    # 0.12 of headroom, growing 4% of the current 0.83 per hour => 3.6 h.
    assert saturation_eta(result, 4.0) == pytest.approx(3.614, rel=1e-3)
    assert saturation_eta(result, 0.0) is None
    assert saturation_eta(result, -1.0) is None
    saturated = compute(plan, est, snap(kv=0.97, running=200), "snap.txt")
    assert saturation_eta(saturated, 4.0) is None
