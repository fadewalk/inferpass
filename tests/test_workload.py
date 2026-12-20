import os

import pytest

from inferpass.bench import parse as parse_bench
from inferpass.gate import compare
from inferpass.workload import (
    LONGER,
    MATCHED,
    SHORTER,
    UNMEASURED,
    TrafficShape,
    compare as compare_traffic,
    describe,
    parse as parse_traffic,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(HERE, "examples")


def _hist(name: str, bounds: list, total: float = 100.0) -> str:
    lines = []
    for bound, cumulative in bounds:
        le = "+Inf" if bound == float("inf") else str(float(bound))
        lines.append(f'{name}_bucket{{le="{le}",model_name="m"}} {cumulative}')
    lines.append(f"{name}_count{{model_name=\"m\"}} {total}")
    return "\n".join(lines)


def _snapshot(tmp_path, prompt_bounds, output_bounds, name="snap.txt"):
    text = "\n".join(
        [
            _hist("vllm:request_prompt_tokens", prompt_bounds),
            _hist("vllm:request_generation_tokens", output_bounds),
        ]
    )
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_example_traffic_snapshot_quantiles():
    shape = parse_traffic(os.path.join(EXAMPLES, "metrics-traffic.txt"))
    assert shape.notes == []
    assert shape.prompt_p50 == pytest.approx(1621.333, abs=0.5)
    assert shape.prompt_p95 == pytest.approx(7168.0)
    assert shape.output_p50 == pytest.approx(372.364, abs=0.5)
    assert shape.output_p95 == pytest.approx(1626.35, abs=1.0)


def test_vllm_bench_parser_records_mean_token_counts():
    bench = parse_bench(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    assert bench.extra["prompt_tokens_mean"] == pytest.approx(1024.0, abs=0.01)
    assert bench.extra["output_tokens_mean"] == pytest.approx(1024.0, abs=0.01)


def test_missing_histograms_are_notes_not_errors(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("vllm:kv_cache_usage_perc 0.5\n", encoding="utf-8")
    shape = parse_traffic(str(path))
    assert shape.prompt_p50 is None
    assert shape.output_p50 is None
    assert len(shape.notes) == 2


def test_matched_shape_is_verified():
    bench = parse_bench(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    shape = TrafficShape(
        source_file="prod.txt", prompt_p50=1600.0, output_p50=1000.0
    )
    result = compare_traffic(bench, shape)
    assert result.verified
    assert [c.status for c in result.checks] == [MATCHED, MATCHED]


def test_shorter_prompt_is_flagged():
    bench = parse_bench(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    shape = TrafficShape(
        source_file="prod.txt",
        prompt_p50=4096.0,
        prompt_p95=8192.0,
        output_p50=1000.0,
    )
    result = compare_traffic(bench, shape)
    assert not result.verified
    prompt = result.checks[0]
    assert prompt.status == SHORTER
    assert prompt.ratio == pytest.approx(0.25, abs=1e-3)
    text = describe(prompt)
    assert "4.0× shorter" in text
    assert "prefill" in text


def test_longer_output_uses_mean_output_against_p50():
    bench = parse_bench(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    shape = parse_traffic(os.path.join(EXAMPLES, "metrics-traffic.txt"))
    result = compare_traffic(bench, shape)
    statuses = {c.key: c.status for c in result.checks}
    assert statuses == {"prompt": MATCHED, "output": LONGER}
    assert "2.8× longer" in describe(result.checks[1])


def test_benchmark_without_token_counts_is_unmeasured():
    bench = parse_bench(os.path.join(EXAMPLES, "bench-guidellm.json"))
    shape = parse_traffic(os.path.join(EXAMPLES, "metrics-traffic.txt"))
    result = compare_traffic(bench, shape)
    assert not result.verified
    assert all(c.status == UNMEASURED for c in result.checks)
    assert "does not report per-request token counts" in describe(result.checks[0])


def test_gate_caps_pass_at_warn_on_traffic_mismatch():
    bench = parse_bench(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    shape = parse_traffic(os.path.join(EXAMPLES, "metrics-traffic.txt"))
    result = compare(bench, bench, traffic=shape)
    assert result.verdict == "WARN"
    assert result.exit_code == 0
    assert result.traffic is not None and not result.traffic.verified
    assert any("traffic shape:" in r for r in result.reasons)


def test_gate_keeps_pass_when_traffic_matches():
    bench = parse_bench(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    shape = TrafficShape(source_file="prod.txt", prompt_p50=1024.0, output_p50=1024.0)
    result = compare(bench, bench, traffic=shape)
    assert result.verdict == "PASS"
    assert result.traffic is not None and result.traffic.verified


def test_gate_keeps_fail_when_traffic_mismatches():
    base = parse_bench(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    cand = parse_bench(os.path.join(EXAMPLES, "bench-vllm-candidate.json"))
    shape = TrafficShape(source_file="prod.txt", prompt_p50=8192.0, output_p50=1024.0)
    result = compare(base, cand, traffic=shape)
    assert result.verdict == "FAIL"
    assert result.exit_code == 1
    assert any("traffic shape:" in r for r in result.reasons)


def test_missing_traffic_histogram_caps_pass_at_warn():
    bench = parse_bench(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    shape = TrafficShape(source_file="prod.txt")
    result = compare(bench, bench, traffic=shape)
    assert result.verdict == "WARN"
    assert any("could not check prompts" in r for r in result.reasons)


def test_invalid_factor_is_rejected():
    bench = parse_bench(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    with pytest.raises(ValueError, match="factor"):
        compare_traffic(bench, TrafficShape(source_file="x"), factor=1.0)