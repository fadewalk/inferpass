"""Tests for slow-drift detection.

The scenario that matters: every release is 3% slower, so the gate passes each
time, and the service has lost 15% by the fifth release.
"""

from inferpass.bench import BenchResult
from inferpass.trend import analyze, summarize


def run(ttft, tpot=31.8, tput=8200.0, cost=None, label="run"):
    result = BenchResult(
        source_file=f"{label}.json",
        ttft_p95_ms=ttft,
        tpot_p95_ms=tpot,
        output_throughput=tput,
    )
    if cost is not None:
        result.extra["cost_per_million_output_tokens"] = cost
    return result


def ttft_trend(records, **kwargs):
    return next(t for t in analyze(records, **kwargs) if t.metric == "ttft_p95_ms")


def test_five_small_steps_add_up_to_creep():
    # 402 -> 414 -> 426 -> 439 -> 452 -> 466: every step is +3%, under the 10%
    # gate threshold, but the run totals +15.9%.
    values = [402, 414, 426, 439, 452, 466]
    trend = ttft_trend([run(v, label=f"r{i}") for i, v in enumerate(values)])
    assert trend.run_length == 5
    assert trend.run_pct > 15
    assert trend.cumulative_pct > 15
    assert trend.verdict == "creep"


def test_flat_history_is_stable():
    trend = ttft_trend([run(402, label=f"r{i}") for i in range(5)])
    assert trend.run_length == 0
    assert trend.verdict == "stable"


def test_two_runs_are_not_enough_to_call_it_drift():
    trend = ttft_trend([run(402), run(440)])
    assert trend.verdict == "insufficient"


def test_a_recovery_breaks_the_run():
    # Worse, then better: the most recent step is in the good direction, so the
    # consecutive-worsening count must reset rather than remember old sins.
    values = [402, 430, 450, 470, 455]
    trend = ttft_trend([run(v, label=f"r{i}") for i, v in enumerate(values)])
    assert trend.run_length == 0
    assert trend.verdict == "stable"


def test_throughput_drift_is_directional():
    # Throughput shrinking 2% per run is a regression, not an improvement.
    values = [8200, 8036, 7875, 7718, 7564]
    trends = analyze([run(402, tput=v, label=f"r{i}") for i, v in enumerate(values)])
    tput = next(t for t in trends if t.metric == "output_throughput")
    assert tput.run_length == 4
    assert tput.run_pct < -5
    assert tput.verdict == "creep"


def test_cost_drift_uses_the_stored_extra_field():
    values = [0.12, 0.124, 0.128, 0.132, 0.137]
    trends = analyze([run(402, cost=v, label=f"r{i}") for i, v in enumerate(values)])
    cost = next(t for t in trends if t.metric == "cost_per_million_output_tokens")
    assert cost.verdict == "creep"


def test_summary_reports_which_metrics_are_creeping():
    values = [402, 414, 426, 439, 452, 466]
    summary = summarize(analyze([run(v, label=f"r{i}") for i, v in enumerate(values)]))
    assert summary["verdict"] == "CREEP"
    assert "ttft_p95_ms" in summary["creeping"]


def test_run_starts_at_the_last_direction_change():
    # 402 -> 420 -> 402 -> 414 -> 426 -> 439: the first two steps are noise, then
    # three consecutive increases. The run must count only the last three.
    values = [402, 420, 402, 414, 430, 448]
    trend = ttft_trend([run(v, label=f"r{i}") for i, v in enumerate(values)])
    assert trend.run_length == 3
    assert trend.verdict == "creep"
