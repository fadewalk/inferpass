"""Command line interface.

    inferpass plan   -f plan.yaml
    inferpass sweep  -f plan.yaml
    inferpass gate   --baseline cand.json --candidate next.json
    inferpass baseline save --name qwen3-h100 --file cand.json
    inferpass baseline list
    inferpass trend  --name qwen3-h100  # slow drift across stored runs
    inferpass observe --metrics snap.txt --expect plan.yaml
    inferpass headroom -f plan.yaml --metrics snap.txt
    inferpass catalog gpus
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from . import __version__
from . import baseline as baseline_store
from .bench import BenchResult, parse as parse_bench
from .catalog import MODELS, list_gpus, list_models
from .estimator import estimate, sweep
from .gate import compare
from .headroom import compute as compute_headroom
from .headroom import exit_code as headroom_exit
from .headroom import saturation_eta
from .observe import (
    compare as compare_observation,
    load_expectation,
    observe as measure,
    read as read_metrics,
)
from .readback import parse as parse_readback
from .workload import parse as parse_traffic
from .report import (
    render_gate,
    render_headroom,
    render_observe,
    render_plan,
    render_sweep,
    render_trend,
)
from .schema import ConfigError, plan_from_dict, validate_plan
from .trend import analyze, summarize


def _die(message: str) -> "None":
    print(f"inferpass: error: {message}", file=sys.stderr)
    raise SystemExit(2)


def _load_plan(path: str) -> Dict[str, Any]:
    file = Path(path)
    if not file.exists():
        _die(f"plan file not found: {path}")
    try:
        raw = yaml.safe_load(file.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        _die(f"invalid YAML in {path}: {exc}")
    if raw is None:
        _die(f"plan file is empty: {path}")
    return raw


def _apply_cost_basis(plan, value: Optional[str]):
    """CLI flag wins over the plan file, then re-validate."""
    if value:
        plan.options = replace(plan.options, cost_basis=value)
        validate_plan(plan)
    return plan


def _emit(markdown: str, output: Optional[str], payload: Dict[str, Any], as_json: bool) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False) if as_json else markdown
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(text + ("" if text.endswith("\n") else "\n"), encoding="utf-8")
        print(f"wrote {output}")
    else:
        print(text)


def cmd_plan(args: argparse.Namespace) -> int:
    raw = _load_plan(args.file)
    try:
        plan = _apply_cost_basis(plan_from_dict(raw, source=args.file), args.cost_basis)
        est = estimate(plan)
    except (ConfigError, ValueError) as exc:
        _die(str(exc))
    _emit(render_plan(plan, est), args.output, est.to_dict(), args.json)
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    raw = _load_plan(args.file)
    try:
        plan = _apply_cost_basis(plan_from_dict(raw, source=args.file), args.cost_basis)
        results = sweep(plan)
    except (ConfigError, ValueError) as exc:
        _die(str(exc))
    payload = {"plan": plan.to_dict(), "candidates": [e.to_dict() for e in results]}
    _emit(render_sweep(results), args.output, payload, args.json)
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    if args.baseline and args.baseline_name:
        _die("use either --baseline or --baseline-name, not both")
    try:
        if args.baseline_name:
            record = baseline_store.latest(args.baseline_name, db_path=args.db)
            if record is None:
                _die(f"no baseline named {args.baseline_name!r} in {args.db}")
            base = record.result
        elif args.baseline:
            base = parse_bench(args.baseline)
        else:
            _die("one of --baseline or --baseline-name is required")
        cand = parse_bench(args.candidate)
    except FileNotFoundError as exc:
        _die(f"benchmark file not found: {exc.filename}")
    except json.JSONDecodeError as exc:
        _die(f"benchmark file is not valid JSON: {exc}")

    readback = None
    if args.readback:
        try:
            readback = parse_readback(args.readback)
        except FileNotFoundError as exc:
            _die(f"readback file not found: {exc.filename}")
        except ValueError as exc:
            _die(str(exc))

    traffic = None
    if args.traffic:
        try:
            traffic = parse_traffic(args.traffic)
        except FileNotFoundError as exc:
            _die(f"traffic snapshot not found: {exc.filename}")

    result = compare(
        base,
        cand,
        latency_threshold_pct=args.latency_threshold,
        throughput_threshold_pct=args.throughput_threshold,
        readback=readback,
        traffic=traffic,
    )
    _emit(render_gate(result), args.output, result.to_dict(), args.json)
    return result.exit_code


def cmd_baseline(args: argparse.Namespace) -> int:
    if args.action == "save":
        try:
            result = parse_bench(args.file)
        except FileNotFoundError:
            _die(f"benchmark file not found: {args.file}")
        record = baseline_store.save(
            args.name, result, db_path=args.db, fingerprint=args.fingerprint
        )
        print(
            f"saved baseline #{record.id} {record.name!r} "
            f"({record.created_at}) -> {args.db}"
        )
        return 0
    if args.action == "list":
        records = baseline_store.history(args.name, db_path=args.db)
        if args.json:
            print(json.dumps([r.to_dict() for r in records], indent=2))
            return 0
        if not records:
            print("no baselines")
            return 0
        def show(value, digits=1):
            return "-" if value is None else f"{value:,.{digits}f}"

        for record in records:
            values = record.result.metrics()
            print(
                f"#{record.id:<4} {record.name:<28} {record.created_at}  "
                f"ttft_p95={show(values.get('ttft_p95_ms'))} "
                f"tpot_p95={show(values.get('tpot_p95_ms'))} "
                f"tput={show(values.get('output_throughput'))}"
            )
        return 0
    _die(f"unknown baseline action: {args.action}")
    return 2


def cmd_headroom(args: argparse.Namespace) -> int:
    raw = _load_plan(args.file)
    try:
        plan = _apply_cost_basis(plan_from_dict(raw, source=args.file), args.cost_basis)
        estimate_result = estimate(plan)
    except (ConfigError, ValueError) as exc:
        _die(str(exc))

    samples = None
    if args.metrics:
        try:
            samples = read_metrics(args.metrics)
        except FileNotFoundError:
            _die(f"metrics file not found: {args.metrics}")

    result = compute_headroom(
        plan,
        estimate_result,
        samples,
        source_metrics=args.metrics,
        tight_below_pct=args.tight_below,
    )
    eta = saturation_eta(result, args.growth_pct_per_hour) if args.growth_pct_per_hour else None

    payload = result.to_dict()
    payload["slo"] = {"ttft_ms": plan.slo.ttft_ms, "tpot_ms": plan.slo.tpot_ms}
    payload["binding_constraint"] = estimate_result.bottleneck
    if eta is not None:
        payload["eta_hours"] = round(eta, 2)
    _emit(render_headroom(result, plan, estimate_result, eta), args.output, payload, args.json)
    return headroom_exit(result, fail_on_tight=args.fail_on_tight)


def cmd_observe(args: argparse.Namespace) -> int:
    try:
        samples = read_metrics(args.metrics)
        previous = read_metrics(args.previous) if args.previous else None
        expectation = load_expectation(args.expect)
    except FileNotFoundError as exc:
        _die(f"file not found: {exc.filename or exc}")
    except (ConfigError, ValueError, json.JSONDecodeError) as exc:
        _die(str(exc))

    if args.previous and args.window_seconds is None:
        _die("--window-seconds is required with --previous")
    window_s = args.window_seconds if args.previous else args.uptime_seconds

    observation = measure(
        samples,
        args.metrics,
        previous=previous,
        window_s=window_s,
        ttft_slo_ms=args.ttft_slo_ms if args.ttft_slo_ms is not None else expectation.ttft_slo_ms,
        tpot_slo_ms=args.tpot_slo_ms if args.tpot_slo_ms is not None else expectation.tpot_slo_ms,
        hourly_cost_usd=expectation.hourly_cost_usd,
    )
    result = compare_observation(observation, expectation, tolerance_pct=args.tolerance)
    _emit(render_observe(result), args.output, result.to_dict(), args.json)

    if args.save:
        if not args.name:
            _die("--save requires --name")
        bench = BenchResult(
            source_file=args.metrics,
            ttft_p95_ms=observation.ttft_p95_ms,
            tpot_p95_ms=observation.tpot_p95_ms,
            output_throughput=observation.output_tokens_per_s,
            request_throughput=observation.requests_per_s,
        )
        bench.extra["cost_per_million_output_tokens"] = (
            observation.usd_per_million_output_tokens
        )
        bench.extra["observed_at"] = "live"
        baseline_store.save(args.name, bench, db_path=args.db)
        print(f"saved baseline {args.name!r} to {args.db}", file=sys.stderr)
    return result.exit_code


def cmd_trend(args: argparse.Namespace) -> int:
    records = baseline_store.history(args.name, db_path=args.db)
    if not records:
        _die(f"no baselines named {args.name!r} in {args.db}")
    records.reverse()  # oldest first
    if args.window and len(records) > args.window:
        records = records[-args.window:]
    trends = analyze(
        [r.result for r in records], threshold=args.threshold, min_run=args.min_run
    )
    payload = summarize(trends)
    payload["baseline"] = args.name
    payload["runs"] = len(records)
    _emit(
        render_trend(trends, args.name, records, args.threshold, args.min_run),
        args.output,
        payload,
        args.json,
    )
    if args.fail_on_creep and payload["verdict"] == "CREEP":
        return 1
    return 0


def cmd_catalog(args: argparse.Namespace) -> int:
    if args.what == "gpus":
        for name in list_gpus():
            print(name)
    else:
        for name in list_models():
            spec = MODELS[name]
            extra = (
                f" active={spec.active_params_b}B"
                if spec.active_params_b
                else ""
            )
            print(f"{name:<20} {spec.params_b:>6.1f}B  {spec.layers} layers{extra}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inferpass",
        description="The release gate for LLM inference: goodput, headroom and $/M tokens.",
    )
    parser.add_argument("--version", action="version", version=f"inferpass {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="estimate capacity, goodput and cost from a plan file")
    p_plan.add_argument("-f", "--file", required=True, help="plan YAML")
    p_plan.add_argument("-o", "--output", help="write Markdown report to this path")
    p_plan.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    p_plan.add_argument(
        "--cost-basis",
        choices=["tp", "count"],
        default=None,
        help="charge only the GPUs in use (tp) or the whole node (count)",
    )
    p_plan.set_defaults(func=cmd_plan)

    p_sweep = sub.add_parser("sweep", help="compare precision and TP combinations")
    p_sweep.add_argument("-f", "--file", required=True, help="plan YAML")
    p_sweep.add_argument("-o", "--output", help="write Markdown report to this path")
    p_sweep.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    p_sweep.add_argument(
        "--cost-basis",
        choices=["tp", "count"],
        default=None,
        help="charge only the GPUs in use (tp) or the whole node (count)",
    )
    p_sweep.set_defaults(func=cmd_sweep)

    p_gate = sub.add_parser("gate", help="compare a candidate benchmark against a baseline")
    p_gate.add_argument("--baseline", help="baseline benchmark JSON")
    p_gate.add_argument("--baseline-name", help="baseline name in the local store")
    p_gate.add_argument("--candidate", help="candidate benchmark JSON")
    p_gate.add_argument(
        "--latency-threshold",
        type=float,
        default=10.0,
        help="allowed latency regression in percent (default: 10)",
    )
    p_gate.add_argument(
        "--throughput-threshold",
        type=float,
        default=5.0,
        help="allowed throughput regression in percent (default: 5)",
    )
    p_gate.add_argument(
        "--readback",
        help="JSON with declared/observed server config; caps PASS at WARN when "
        "a declared field is not confirmed (see docs/CONFIGURATION.md)",
    )
    p_gate.add_argument(
        "--traffic",
        help="Prometheus /metrics snapshot from production; compares its prompt and "
        "generation length histograms with the benchmark's mean lengths and caps "
        "PASS at WARN when the workload shape is not representative",
    )
    p_gate.add_argument("--db", default=baseline_store.DEFAULT_DB, help="baseline database")
    p_gate.add_argument("-o", "--output", help="write Markdown report to this path")
    p_gate.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    p_gate.set_defaults(func=cmd_gate)

    p_base = sub.add_parser("baseline", help="manage stored baselines")
    base_sub = p_base.add_subparsers(dest="action", required=True)
    p_save = base_sub.add_parser("save", help="store a benchmark as a named baseline")
    p_save.add_argument("--name", required=True)
    p_save.add_argument("--file", required=True)
    p_save.add_argument("--fingerprint", help="optional config fingerprint")
    p_save.add_argument("--db", default=baseline_store.DEFAULT_DB)
    p_save.set_defaults(func=cmd_baseline)
    p_list = base_sub.add_parser("list", help="list stored baselines")
    p_list.add_argument("--name", help="filter by name")
    p_list.add_argument("--db", default=baseline_store.DEFAULT_DB)
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=cmd_baseline)

    p_head = sub.add_parser(
        "headroom", help="how much room is left right now, from a live snapshot"
    )
    p_head.add_argument("-f", "--file", required=True, help="plan YAML")
    p_head.add_argument(
        "--metrics", help="Prometheus text snapshot; without it, plan capacity only"
    )
    p_head.add_argument(
        "--tight-below",
        type=float,
        default=25.0,
        help="headroom percent below which the verdict is TIGHT (default: 25)",
    )
    p_head.add_argument(
        "--growth-pct-per-hour",
        type=float,
        help="KV growth per hour, to estimate time to the watermark",
    )
    p_head.add_argument(
        "--fail-on-tight",
        action="store_true",
        help="exit 1 on TIGHT as well as SATURATED",
    )
    p_head.add_argument("--cost-basis", choices=("tp", "count"), help="override cost basis")
    p_head.add_argument("-o", "--output", help="write Markdown report to this path")
    p_head.add_argument("--json", action="store_true", help="emit JSON")
    p_head.set_defaults(func=cmd_headroom)

    p_obs = sub.add_parser(
        "observe",
        help="compare a live /metrics snapshot against what plan promised",
    )
    p_obs.add_argument("--metrics", required=True, help="Prometheus text snapshot")
    p_obs.add_argument(
        "--expect",
        required=True,
        help="plan YAML, `inferpass plan --json` output, or a bench JSON",
    )
    p_obs.add_argument("--previous", help="earlier snapshot, to measure an interval")
    p_obs.add_argument(
        "--window-seconds", type=float, help="seconds between --previous and --metrics"
    )
    p_obs.add_argument(
        "--uptime-seconds",
        type=float,
        help="process uptime for a single snapshot (lifetime average)",
    )
    p_obs.add_argument("--ttft-slo-ms", type=float, help="override the plan's TTFT SLO")
    p_obs.add_argument("--tpot-slo-ms", type=float, help="override the plan's TPOT SLO")
    p_obs.add_argument(
        "--tolerance",
        type=float,
        default=10.0,
        help="deviation in percent treated as a match (default: 10)",
    )
    p_obs.add_argument(
        "--save", action="store_true", help="store the observation as a baseline"
    )
    p_obs.add_argument("--name", help="baseline name, required with --save")
    p_obs.add_argument("--db", default=baseline_store.DEFAULT_DB)
    p_obs.add_argument("-o", "--output", help="write Markdown report to this path")
    p_obs.add_argument("--json", action="store_true", help="emit JSON")
    p_obs.set_defaults(func=cmd_observe)

    p_trend = sub.add_parser(
        "trend", help="detect slow drift across stored baselines of the same name"
    )
    p_trend.add_argument("--name", required=True, help="baseline name")
    p_trend.add_argument("--db", default=baseline_store.DEFAULT_DB)
    p_trend.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="override every metric's drift budget (default: 10%% latency/cost, 5%% throughput)",
    )
    p_trend.add_argument(
        "--min-run",
        type=int,
        default=3,
        help="consecutive worsening steps required before calling it drift",
    )
    p_trend.add_argument(
        "--window", type=int, default=0, help="only consider the last N runs"
    )
    p_trend.add_argument(
        "--fail-on-creep",
        action="store_true",
        help="exit 1 when drift is detected, for use in a scheduled job",
    )
    p_trend.add_argument("-o", "--output", help="write Markdown report to this path")
    p_trend.add_argument("--json", action="store_true", help="emit JSON")
    p_trend.set_defaults(func=cmd_trend)

    p_cat = sub.add_parser("catalog", help="show built-in GPUs or models")
    p_cat.add_argument("what", choices=["gpus", "models"])
    p_cat.set_defaults(func=cmd_catalog)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "func", None) is None:
        parser.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
