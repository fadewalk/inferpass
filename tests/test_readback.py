import json
import os

import pytest

from inferpass.bench import parse as parse_bench
from inferpass.gate import compare
from inferpass.readback import MATCHED, MISMATCHED, UNOBSERVED, parse as parse_readback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = os.path.join(HERE, "examples")


def _write(tmp_path, payload, name="readback.json"):
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_matching_readback_verifies():
    rb = parse_readback(os.path.join(EXAMPLES, "readback-match.json"))
    assert rb.verified
    assert len(rb.checks) == 6
    assert all(c.status == MATCHED for c in rb.checks)


def test_mismatch_and_unobserved_are_named():
    rb = parse_readback(os.path.join(EXAMPLES, "readback-mismatch.json"))
    assert not rb.verified
    statuses = {c.key: c.status for c in rb.checks}
    assert statuses["kv_cache_dtype"] == MISMATCHED
    assert statuses["prefix_caching"] == UNOBSERVED


def test_model_org_prefix_and_version_v_are_normalized(tmp_path):
    path = _write(
        tmp_path,
        {
            "declared": {
                "model": "Qwen3-32B",
                "engine_version": "0.31.0",
                "max_model_len": 32768,
            },
            "observed": {
                "model": "Qwen/Qwen3-32B",
                "engine_version": "v0.31.0",
                "max_model_len": 32768.0,
            },
        },
    )
    assert parse_readback(path).verified


def test_non_scalar_value_is_a_usage_error(tmp_path):
    path = _write(
        tmp_path,
        {"declared": {"kv_cache_dtype": {"a": 1}}, "observed": {"kv_cache_dtype": "fp8"}},
    )
    with pytest.raises(ValueError, match="scalar"):
        parse_readback(path)


def test_empty_declared_is_a_usage_error(tmp_path):
    path = _write(tmp_path, {"declared": {}, "observed": {"model": "x"}})
    with pytest.raises(ValueError, match="declared"):
        parse_readback(path)


def test_matching_readback_keeps_pass():
    bench = parse_bench(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    rb = parse_readback(os.path.join(EXAMPLES, "readback-match.json"))
    result = compare(bench, bench, readback=rb)
    assert result.verdict == "PASS"
    assert result.exit_code == 0
    assert result.readback is not None and result.readback.verified


def test_mismatch_caps_a_pass_at_warn():
    bench = parse_bench(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    rb = parse_readback(os.path.join(EXAMPLES, "readback-mismatch.json"))
    result = compare(bench, bench, readback=rb)
    assert result.verdict == "WARN"
    # a wrong claim is not a regression; the exit code stays 0
    assert result.exit_code == 0
    assert any("kv_cache_dtype declared 'fp8'" in r for r in result.reasons)
    assert any("could not confirm prefix_caching" in r for r in result.reasons)


def test_mismatch_does_not_mask_a_fail():
    base = parse_bench(os.path.join(EXAMPLES, "bench-vllm-real.json"))
    cand = parse_bench(os.path.join(EXAMPLES, "bench-vllm-candidate.json"))
    rb = parse_readback(os.path.join(EXAMPLES, "readback-mismatch.json"))
    result = compare(base, cand, readback=rb)
    assert result.verdict == "FAIL"
    assert result.exit_code == 1
    assert any("readback mismatch" in r for r in result.reasons)


def test_benchmark_model_disagreement_is_caught():
    # The readback's observed model is the vllm-real example's model; compare it
    # against a benchmark that names a different one.
    bench = parse_bench(os.path.join(EXAMPLES, "bench-guidellm.json"))
    rb = parse_readback(os.path.join(EXAMPLES, "readback-match.json"))
    result = compare(bench, bench, readback=rb)
    assert result.verdict == "WARN"
    assert any("model (benchmark file vs readback)" in r for r in result.reasons)