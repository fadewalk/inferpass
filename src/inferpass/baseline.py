"""Local baseline store (SQLite, zero setup).

A baseline is the reference measurement a release is judged against. Keeping
them locally keeps the tool usable in an air-gapped CI runner; the schema is
intentionally boring so it can be exported to Postgres/Object Storage later.
"""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .bench import BenchResult

DEFAULT_DB = os.environ.get("INFERPASS_DB", ".inferpass/baselines.db")


@dataclass
class BaselineRecord:
    id: int
    name: str
    created_at: str
    fingerprint: Optional[str]
    result: BenchResult

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "created_at": self.created_at,
            "fingerprint": self.fingerprint,
            "metrics": self.result.metrics(),
            "source_file": self.result.source_file,
        }


def _connect(db_path: str) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS baselines (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            fingerprint TEXT,
            source TEXT,
            metrics_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_baselines_name ON baselines(name, id DESC)"
    )
    conn.commit()
    return conn


def save(
    name: str,
    result: BenchResult,
    db_path: str = DEFAULT_DB,
    fingerprint: Optional[str] = None,
    created_at: Optional[str] = None,
) -> BaselineRecord:
    """`created_at` exists for backfilling history from CI artifacts; leave it
    unset for a normal save."""
    created = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload = json.dumps(result.to_dict(), sort_keys=True)
    conn = _connect(db_path)
    try:
        cur = conn.execute(
            "INSERT INTO baselines (name, created_at, fingerprint, source, metrics_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (name, created, fingerprint, result.source_file, payload),
        )
        conn.commit()
        record_id = int(cur.lastrowid)
    finally:
        conn.close()
    return BaselineRecord(record_id, name, created, fingerprint, result)


def latest(name: str, db_path: str = DEFAULT_DB) -> Optional[BaselineRecord]:
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT id, name, created_at, fingerprint, metrics_json "
            "FROM baselines WHERE name = ? ORDER BY id DESC LIMIT 1",
            (name,),
        ).fetchone()
    finally:
        conn.close()
    return _row_to_record(row)


def history(name: Optional[str] = None, db_path: str = DEFAULT_DB) -> List[BaselineRecord]:
    conn = _connect(db_path)
    try:
        if name:
            rows = conn.execute(
                "SELECT id, name, created_at, fingerprint, metrics_json "
                "FROM baselines WHERE name = ? ORDER BY id DESC",
                (name,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, name, created_at, fingerprint, metrics_json "
                "FROM baselines ORDER BY id DESC LIMIT 100"
            ).fetchall()
    finally:
        conn.close()
    return [r for r in (_row_to_record(row) for row in rows) if r]


def _row_to_record(row) -> Optional[BaselineRecord]:
    if not row:
        return None
    record_id, name, created, fingerprint, payload = row
    data = json.loads(payload)
    result = BenchResult(
        source_file=data.get("source_file", "<baseline>"),
        model=data.get("model"),
        num_requests=data.get("num_requests"),
        duration_s=data.get("duration_s"),
        ttft_mean_ms=data.get("ttft_mean_ms"),
        ttft_p95_ms=data.get("ttft_p95_ms"),
        ttft_p99_ms=data.get("ttft_p99_ms"),
        tpot_mean_ms=data.get("tpot_mean_ms"),
        tpot_p95_ms=data.get("tpot_p95_ms"),
        tpot_p99_ms=data.get("tpot_p99_ms"),
        request_throughput=data.get("request_throughput"),
        output_throughput=data.get("output_throughput"),
        total_token_throughput=data.get("total_token_throughput"),
        extra=data.get("extra") or {},
    )
    return BaselineRecord(record_id, name, created, fingerprint, result)
