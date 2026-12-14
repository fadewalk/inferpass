import json
import os

from inferpass.bench import parse
from inferpass.gate import compare

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(HERE, "examples")


def test_parse_vllm_style_output():
    result = parse(os.path.join(EXAMPLES, "bench-baseline.json"))
    assert result.ttft_p95_ms and result.ttft_p95_ms > 0
    assert result.tpot_p95_ms and result.tpot_p95_ms > 0
    assert result.output_throughput and result.output_throughput > 0
    assert len(result.raw_ttft_ms) >= 20
    assert len(result.raw_tpot_ms) >= 20


def test_self_comparison_passes():
    base = parse(os.path.join(EXAMPLES, "bench-baseline.json"))
    result = compare(base, base)
    assert result.verdict == "PASS"
    assert result.exit_code == 0


def test_moderate_regression_warns():
    base = parse(os.path.join(EXAMPLES, "bench-baseline.json"))
    cand = parse(os.path.join(EXAMPLES, "bench-candidate-warn.json"))
    result = compare(base, cand)
    assert result.verdict in {"WARN", "FAIL"}
    ttft = next(c for c in result.checks if c.metric == "ttft_p95_ms")
    assert ttft.delta_pct and ttft.delta_pct > 10
    assert ttft.severity in {"warn", "fail"}


def test_large_regression_fails():
    base = parse(os.path.join(EXAMPLES, "bench-baseline.json"))
    cand = parse(os.path.join(EXAMPLES, "bench-candidate-fail.json"))
    result = compare(base, cand)
    assert result.verdict == "FAIL"
    assert result.exit_code == 1
    assert result.reasons


def test_ci_is_reported_when_samples_exist():
    base = parse(os.path.join(EXAMPLES, "bench-baseline.json"))
    cand = parse(os.path.join(EXAMPLES, "bench-candidate-fail.json"))
    result = compare(base, cand)
    ttft = next(c for c in result.checks if c.metric == "ttft_p95_ms")
    assert ttft.ci_low is not None and ttft.ci_high is not None
    assert ttft.ci_low < ttft.ci_high


def test_missing_metric_is_not_a_false_pass(tmp_path):
    payload = {"model_id": "x", "completed": 10}
    path = tmp_path / "empty.json"
    path.write_text(json.dumps(payload))
    base = parse(str(path))
    result = compare(base, base)
    assert result.verdict in {"WARN", "FAIL"}


def test_one_sided_metric_is_not_a_pass():
    # GuideLLM computes goodput only when latency objectives are configured, so a
    # comparison can legitimately have it on one side only. That is not a pass.
    base = parse(os.path.join(EXAMPLES, "bench-guidellm.json"))
    cand = parse(os.path.join(EXAMPLES, "bench-guidellm.json"))
    cand.extra.pop("request_goodput")
    result = compare(base, cand)
    assert result.verdict == "WARN"
    assert result.exit_code == 0
    goodput = next(c for c in result.checks if c.metric == "request_goodput")
    assert goodput.severity == "missing"
    assert any("not measured on both sides" in r for r in result.reasons)

