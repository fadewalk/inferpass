"""Tests for the Prometheus reader and the post-change verification.

The interesting cases are the ones where a naive implementation would lie:
a quantile that lands in the +Inf bucket, a counter that reset between two
scrapes, and a joint SLO that a per-constraint histogram cannot know.
"""

import json

import pytest

from inferpass import metrics
from inferpass.observe import (
    Expectation,
    compare,
    load_expectation,
    observe,
)
from inferpass.schema import ConfigError

M = 'model_name="m"'


def snapshot(ttft, tpot, tokens=0.0, requests=0.0, uptime_note=""):
    lines = [
        "# HELP vllm:generation_tokens_total tokens",
        "# TYPE vllm:generation_tokens_total counter",
        f"vllm:generation_tokens_total{{{M}}} {tokens}",
        f"vllm:request_success_total{{finished_reason=\"stop\",{M}}} {requests}",
        "# TYPE vllm:time_to_first_token_seconds histogram",
    ]
    for le, cumulative in ttft:
        lines.append(f'vllm:time_to_first_token_seconds_bucket{{le="{le}",{M}}} {cumulative}')
    lines.append(f'vllm:time_to_first_token_seconds_bucket{{le="+Inf",{M}}} {ttft[-1][1]}')
    lines.append("# TYPE vllm:request_time_per_output_token_seconds histogram")
    for le, cumulative in tpot:
        lines.append(
            f'vllm:request_time_per_output_token_seconds_bucket{{le="{le}",{M}}} {cumulative}'
        )
    lines.append(
        f'vllm:request_time_per_output_token_seconds_bucket{{le="+Inf",{M}}} {tpot[-1][1]}'
    )
    lines.append(uptime_note)
    return "\n".join(lines)


def samples(ttft=((0.1, 0.0), (0.2, 50.0), (0.3, 100.0)),
            tpot=((0.01, 0.0), (0.02, 100.0)), **kwargs):
    return metrics.parse(snapshot(list(ttft), list(tpot), **kwargs))


# ---------------------------------------------------------------- parsing


def test_parses_labels_and_values():
    parsed = metrics.parse(
        """
# a comment
plain 1.5
with_labels{a="1",b="x,y",c="say \\"hi\\""} 2.0
scientific 1e3
infinity +Inf
"""
    )
    by_name = {s.name: s for s in parsed}
    assert by_name["plain"].value == 1.5
    assert by_name["with_labels"].labels["b"] == "x,y"
    assert by_name["with_labels"].labels["c"] == 'say "hi"'
    assert by_name["scientific"].value == 1000.0
    assert by_name["infinity"].value == float("inf")


def test_skips_malformed_lines():
    parsed = metrics.parse("good 1\nbroken\nworse{a=} nope\n")
    assert [s.name for s in parsed] == ["good"]


# ---------------------------------------------------------------- quantiles


def test_quantile_interpolates_inside_a_bucket():
    table = [(0.1, 0.0), (0.2, 50.0), (0.3, 100.0)]
    assert metrics.quantile(table, 0.95) == pytest.approx(0.29)
    assert metrics.quantile(table, 0.5) == pytest.approx(0.2)


def test_quantile_in_the_inf_bucket_returns_the_previous_bound():
    table = [(0.1, 50.0), (0.2, 90.0), (float("inf"), 100.0)]
    # The true p95 is somewhere above 0.2; returning 0.2 is a floor, not a guess.
    assert metrics.quantile(table, 0.95) == 0.2


def test_quantile_without_samples_is_none():
    assert metrics.quantile([], 0.95) is None
    assert metrics.quantile([(0.1, 0.0)], 0.95) is None


def test_ratio_below_interpolates_between_bounds():
    table = [(0.1, 0.0), (0.2, 50.0), (0.4, 100.0)]
    assert metrics.ratio_below(table, 0.3) == pytest.approx(0.75)
    assert metrics.ratio_below(table, 0.05) == 0.0
    assert metrics.ratio_below(table, 5.0) == 1.0


def test_buckets_are_summed_across_label_sets():
    parsed = metrics.parse(
        'h_bucket{le="0.1",container="a"} 1\n'
        'h_bucket{le="0.1",container="b"} 2\n'
        'h_bucket{le="0.2",container="a"} 3\n'
    )
    assert metrics.buckets(parsed, "h") == [(0.1, 3.0), (0.2, 3.0)]


# ---------------------------------------------------------------- observation


def test_single_snapshot_gives_distributions_but_no_rates():
    obs = observe(samples(), "snap.txt")
    assert obs.ttft_p95_ms is not None
    assert obs.output_tokens_per_s is None
    assert any("No window" in note for note in obs.notes)


def test_lifetime_window_computes_throughput_and_cost():
    obs = observe(
        samples(tokens=3_600_000.0, requests=3600.0),
        "snap.txt",
        window_s=3600.0,
        hourly_cost_usd=3.0,
    )
    assert obs.window_kind == "lifetime"
    assert obs.output_tokens_per_s == pytest.approx(1000.0)
    assert obs.requests_per_s == pytest.approx(1.0)
    # $3/hour for 1000 tok/s => $0.833 per million output tokens.
    assert obs.usd_per_million_output_tokens == pytest.approx(0.8333, abs=1e-4)


def test_two_snapshots_use_the_delta_not_the_total():
    before = samples(tokens=1_000_000.0, requests=1000.0)
    after = samples(tokens=4_600_000.0, requests=4600.0)
    obs = observe(after, "after.txt", previous=before, window_s=3600.0)
    assert obs.window_kind == "interval"
    assert obs.output_tokens_per_s == pytest.approx(1000.0)


def test_counter_reset_is_reported_not_averaged():
    before = samples(tokens=9_000_000.0)
    after = samples(tokens=1_000.0)
    obs = observe(after, "after.txt", previous=before, window_s=600.0)
    assert obs.output_tokens_per_s is None
    assert any("backwards" in note for note in obs.notes)


def test_joint_slo_attainment_is_reported_as_bounds():
    # TTFT: everything under 0.3s. TPOT: half the requests under 0.02s.
    obs = observe(
        samples(ttft=((0.1, 0.0), (0.3, 100.0)), tpot=((0.01, 0.0), (0.02, 50.0), (0.04, 100.0))),
        "snap.txt",
        ttft_slo_ms=500.0,
        tpot_slo_ms=20.0,
    )
    assert obs.ttft_slo_ratio == pytest.approx(1.0)
    assert obs.tpot_slo_ratio == pytest.approx(0.5)
    assert obs.slo_ratio_upper == pytest.approx(0.5)
    # Frechet lower bound: 1.0 + 0.5 - 1.0 = 0.5, so the bounds collapse here.
    assert obs.slo_ratio_lower == pytest.approx(0.5)


# ---------------------------------------------------------------- comparison


def test_deviation_bands_follow_direction():
    base = Expectation(source="p", kind="plan", ttft_p95_ms=100.0, tpot_p95_ms=100.0)
    ok = observe(samples(ttft=((0.1, 0.0), (0.11, 100.0)), tpot=((0.01, 0.0), (0.011, 100.0))), "s")
    result = compare(ok, base, tolerance_pct=10.0)
    assert {c.verdict for c in result.checks} <= {"MATCH", "BETTER", "UNKNOWN"}
    assert result.exit_code == 0

    slow = observe(samples(ttft=((0.1, 0.0), (0.2, 100.0)), tpot=((0.01, 0.0), (0.02, 100.0))), "s")
    worse = compare(slow, base, tolerance_pct=10.0)
    assert worse.verdict == "WORSE"
    assert worse.exit_code == 1


def test_missing_expected_value_is_unknown_not_a_pass():
    base = Expectation(source="p", kind="bench", ttft_p95_ms=None)
    obs = observe(samples(), "s")
    result = compare(obs, base, tolerance_pct=10.0)
    ttft = next(c for c in result.checks if c.metric == "ttft_p95_ms")
    assert ttft.verdict == "UNKNOWN"


# ---------------------------------------------------------------- expectation


def test_reads_plan_json_output(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            {
                "latency": {"ttft_ms": 300.0, "tpot_ms": 25.0},
                "capacity": {"goodput_output_tokens_s": 7000.0},
                "cost": {"hourly_cost_usd": 3.0, "usd_per_million_output_tokens": 0.12},
            }
        ),
        encoding="utf-8",
    )
    exp = load_expectation(str(path))
    assert exp.kind == "plan"
    assert exp.ttft_p95_ms == 300.0
    assert exp.hourly_cost_usd == 3.0


def test_reads_bench_json_as_expectation(tmp_path):
    path = tmp_path / "bench.json"
    path.write_text(
        json.dumps({"ttft_p95_ms": 400.0, "extra": {"cost_per_million_output_tokens": 0.2}}),
        encoding="utf-8",
    )
    exp = load_expectation(str(path))
    assert exp.kind == "bench"
    assert exp.usd_per_million_output_tokens == 0.2


def test_rejects_unknown_expectation_format(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('{"hello": "world"}', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_expectation(str(path))
