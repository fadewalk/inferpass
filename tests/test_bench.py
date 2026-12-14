"""Tests for the benchmark parsers.

The point of these tests is not that a file parses, but that a value means what
it says: milliseconds stay milliseconds, a percentile is reported only when the
source actually supports it, and a guessed layout is announced rather than
silently trusted.
"""

import json
import os

import pytest

from inferpass.bench import (
    AIPERF,
    GENERIC,
    GUIDELLM,
    VLLM,
    detect_layout,
    parse,
    percentile_value,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(HERE, "examples")


def _load(name):
    with open(os.path.join(EXAMPLES, name), encoding="utf-8") as handle:
        return json.load(handle)


def _parse_payload(tmp_path, payload, name="payload.json", layout=None):
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return parse(str(path), layout=layout)


# --------------------------------------------------------------------------- #
# Layout detection
# --------------------------------------------------------------------------- #


def test_detects_vllm_layout():
    assert detect_layout(_load("bench-vllm-real.json")) == VLLM


def test_detects_aiperf_layout():
    assert detect_layout(_load("bench-aiperf.json")) == AIPERF


def test_detects_guidellm_layout():
    assert detect_layout(_load("bench-guidellm.json")) == GUIDELLM


def test_detects_generic_layout_for_unknown_shape():
    assert detect_layout({"samples": [{"first_byte": 1.2}], "note": "handmade"}) == GENERIC


# --------------------------------------------------------------------------- #
# vLLM
# --------------------------------------------------------------------------- #


def test_vllm_percentile_is_interpolated_between_reported_neighbours():
    # The fixture reports 50/90/99 only. p95 comes from the 90 and 99 entries,
    # and the result has to say so.
    result = parse(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    assert result.layout == VLLM
    expected = 8900.2 + (15465.31 - 8900.2) * (95 - 90) / (99 - 90)
    assert result.ttft_p95_ms == pytest.approx(expected)
    assert any("p95 interpolated" in note for note in result.notes)


def test_vllm_reported_percentile_is_not_labelled_interpolated():
    result = parse(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    assert result.ttft_p99_ms == pytest.approx(15465.31)
    assert not any("p99 interpolated" in note for note in result.notes)


def test_vllm_percentile_above_the_reported_range_is_left_empty(tmp_path):
    result = _parse_payload(
        tmp_path,
        {
            "model_id": "m",
            "completed": 10,
            "mean_ttft_ms": 100.0,
            "percentiles_ttft_ms": [[50.0, 100.0], [90.0, 300.0]],
        },
    )
    assert result.ttft_p95_ms is None
    assert any("no p95" in note for note in result.notes)


def test_vllm_itl_is_not_reported_as_tpot(tmp_path):
    result = _parse_payload(
        tmp_path,
        {
            "model_id": "m",
            "completed": 10,
            "mean_ttft_ms": 100.0,
            "percentiles_ttft_ms": [[50.0, 100.0], [99.0, 200.0]],
            "mean_itl_ms": 12.5,
            "percentiles_itl_ms": [[50.0, 12.0], [99.0, 15.0]],
        },
    )
    assert result.tpot_mean_ms is None
    assert result.tpot_p95_ms is None
    assert result.extra["itl_mean_ms"] == pytest.approx(12.5)
    assert any("TPOT is left empty" in note for note in result.notes)


def test_vllm_keeps_legacy_scalar_percentiles():
    # Files written by older scripts carry p95_ttft_ms directly; those stay valid.
    result = parse(os.path.join(EXAMPLES, "bench-baseline.json"))
    assert result.layout == VLLM
    assert result.ttft_p95_ms == pytest.approx(402.0)
    assert result.tpot_p95_ms == pytest.approx(31.8)


def test_vllm_goodput_is_kept():
    result = parse(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    assert result.extra["request_goodput"] == pytest.approx(11.2)


# --------------------------------------------------------------------------- #
# AIPerf
# --------------------------------------------------------------------------- #


def test_aiperf_uses_the_declared_unit():
    result = parse(os.path.join(EXAMPLES, "bench-aiperf.json"))
    assert result.layout == AIPERF
    assert result.ttft_mean_ms == pytest.approx(347.15)
    assert result.ttft_p95_ms == pytest.approx(612.40)


def test_aiperf_converts_seconds_to_milliseconds(tmp_path):
    result = _parse_payload(
        tmp_path,
        {
            "schema_version": "1.7",
            "time_to_first_token": {"unit": "s", "avg": 0.34715, "p99": 0.81502},
            "request_throughput": {"unit": "requests/sec", "avg": 45.7},
        },
    )
    assert result.ttft_mean_ms == pytest.approx(347.15)
    assert result.ttft_p99_ms == pytest.approx(815.02)


def test_aiperf_drops_a_value_with_an_unknown_unit(tmp_path):
    result = _parse_payload(
        tmp_path,
        {
            "schema_version": "1.7",
            "time_to_first_token": {"unit": "furlongs", "avg": 42.0},
        },
    )
    assert result.ttft_mean_ms is None
    assert any("not recognized" in note for note in result.notes)


def test_aiperf_does_not_invent_tpot():
    result = parse(os.path.join(EXAMPLES, "bench-aiperf.json"))
    assert result.tpot_mean_ms is None
    assert result.extra["itl_mean_ms"] == pytest.approx(3.57)


# --------------------------------------------------------------------------- #
# GuideLLM
# --------------------------------------------------------------------------- #


def test_guidellm_converts_request_latency_from_seconds():
    result = parse(os.path.join(EXAMPLES, "bench-guidellm.json"))
    assert result.layout == GUIDELLM
    # request_latency is documented in seconds; 130.2 s is 130200 ms.
    assert result.extra["e2el_mean_ms"] == pytest.approx(130200.0)
    assert result.ttft_p95_ms == pytest.approx(32.5)


def test_guidellm_prefers_the_total_block_over_successful_only():
    # `successful` reports 31.4, `total` reports 32.5; the gate judges every request.
    result = parse(os.path.join(EXAMPLES, "bench-guidellm.json"))
    assert result.ttft_p95_ms == pytest.approx(32.5)


def test_guidellm_reads_window_level_throughput():
    # `*_per_second` fields are weighted by interval duration, so their mean is
    # throughput over the measurement window, not a per-request rate.
    result = parse(os.path.join(EXAMPLES, "bench-guidellm.json"))
    assert result.request_throughput == pytest.approx(7.79)
    assert result.output_throughput == pytest.approx(39.0)
    assert result.total_token_throughput == pytest.approx(101.0)


def test_guidellm_reads_goodput_and_attainment():
    result = parse(os.path.join(EXAMPLES, "bench-guidellm.json"))
    assert result.extra["request_goodput"] == pytest.approx(7.20)
    assert result.extra["slo_attainment"] == pytest.approx(0.924)


def test_guidellm_without_goodput_reports_no_goodput(tmp_path):
    # Goodput is present only when latency objectives were configured; absent
    # must not be read as zero.
    result = _parse_payload(
        tmp_path,
        {
            "benchmarks": [
                {
                    "duration": 10.0,
                    "metrics": {
                        "time_to_first_token_ms": {"total": {"mean": 20.0, "p95": 25.0}},
                        "requests_per_second": {"total": {"mean": 100.0}},
                    },
                }
            ]
        },
    )
    assert result.request_throughput == pytest.approx(100.0)
    assert "request_goodput" not in result.extra


# --------------------------------------------------------------------------- #
# Honesty
# --------------------------------------------------------------------------- #


def test_generic_layout_announces_that_it_is_guessing(tmp_path):
    result = _parse_payload(tmp_path, {"latency": {"ttft_mean": 5.0}, "whatever": 1})
    assert result.layout == GENERIC
    assert any("matched by name" in note for note in result.notes)


def test_contradictory_percentiles_are_flagged(tmp_path):
    result = _parse_payload(
        tmp_path,
        {
            "model_id": "m",
            "completed": 10,
            "mean_ttft_ms": 100.0,
            "percentiles_ttft_ms": [[95.0, 500.0], [99.0, 400.0]],
        },
    )
    assert result.ttft_p95_ms == pytest.approx(500.0)
    assert result.ttft_p99_ms == pytest.approx(400.0)
    assert any("below p95" in note for note in result.notes)


def test_layout_can_be_forced():
    result = parse(os.path.join(EXAMPLES, "bench-vllm-real.json"), layout="generic")
    assert result.layout == GENERIC
    assert any("matched by name" in note for note in result.notes)


# --------------------------------------------------------------------------- #
# Percentile helper
# --------------------------------------------------------------------------- #


def test_percentile_value_refuses_to_extrapolate():
    value, interpolated = percentile_value([(50.0, 100.0), (90.0, 200.0)], 95.0)
    assert value is None
    assert interpolated is False


def test_percentile_value_interpolates_between_neighbours():
    value, interpolated = percentile_value([(90.0, 200.0), (99.0, 290.0)], 95.0)
    assert value == pytest.approx(250.0)
    assert interpolated is True


def test_percentile_value_reads_a_zero_to_one_scale():
    pairs = [(0.5 * 100, 100.0), (0.95 * 100, 200.0), (0.99 * 100, 300.0)]
    value, interpolated = percentile_value(pairs, 95.0)
    assert value == pytest.approx(200.0)
    assert interpolated is False
