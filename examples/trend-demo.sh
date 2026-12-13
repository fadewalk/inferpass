#!/usr/bin/env bash
# Reproduces examples/reports/trend.md.
#
# Six releases, each 3% slower than the last. Every individual step passes the
# gate; the sequence does not. No GPU and no network are involved.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
CLI=inferpass
[ -x .venv/bin/inferpass ] && CLI=.venv/bin/inferpass

DB=$(mktemp -t inferpass-trend-XXXXXX)

"$PY" - "$DB" <<'PY'
import sys

from inferpass import baseline
from inferpass.bench import BenchResult

# TTFT p95 per release, and the $/1M output-token figure that follows it.
# Dated two weeks apart so the report reads like a real release history.
for i, ttft in enumerate([402, 414, 426, 439, 452, 466]):
    result = BenchResult(
        source_file=f"release-{i + 1}.json",
        ttft_p95_ms=float(ttft),
        tpot_p95_ms=31.8 + i * 0.4,
        output_throughput=8200.0,
        request_throughput=16.0,
    )
    result.extra["cost_per_million_output_tokens"] = round(0.12 * ttft / 402, 4)
    baseline.save(
        "qwen3-h100",
        result,
        db_path=sys.argv[1],
        created_at=f"2026-{9 + i // 2:02d}-{1 + (i % 2) * 14:02d}T09:00:00+00:00",
    )
PY

"$CLI" trend --name qwen3-h100 --db "$DB"
rm -f "$DB"
