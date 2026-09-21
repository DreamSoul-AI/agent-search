from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from filelock import FileLock

SECRET = re.compile(r"^(api[_-]?key|authorization|password|secret|access[_-]?token|refresh[_-]?token)$", re.I)


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: "[REDACTED:field-v1]" if SECRET.match(k) else redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def identity(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(canonical(redact(value)), encoding="utf-8")
    temporary.replace(path)


class Store:
    """Private execution state and redacted events in an atomic local ledger.

    Operational records must round-trip exactly (including opaque Agent state).
    Redaction belongs to event/report copies, never to recovery inputs.
    """
    def __init__(self, root: str | Path = ".agentexp"):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        # Changing journal mode races with another process opening a new ledger.
        # Serialize initialization only; normal transactions still use SQLite WAL.
        with FileLock(str(self.root / "initialize.lock"), timeout=30):
            with self.connection() as connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript("""
                CREATE TABLE IF NOT EXISTS records (
                    kind TEXT NOT NULL, id TEXT NOT NULL, parent TEXT,
                    payload TEXT NOT NULL, PRIMARY KEY(kind,id));
                CREATE INDEX IF NOT EXISTS records_parent ON records(kind,parent);
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, attempt_id TEXT NOT NULL,
                    time REAL NOT NULL, kind TEXT NOT NULL, source TEXT NOT NULL,
                    data TEXT NOT NULL, event_id TEXT NOT NULL UNIQUE);
                CREATE INDEX IF NOT EXISTS event_attempt ON events(attempt_id,seq);
            """)

    @contextmanager
    def connection(self):
        connection = sqlite3.connect(self.root / "ledger.sqlite3", timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def put(self, kind: str, id: str, payload: dict, parent: str | None = None):
        with self.connection() as c:
            c.execute("INSERT INTO records VALUES(?,?,?,?) ON CONFLICT(kind,id) DO UPDATE SET payload=excluded.payload, parent=COALESCE(excluded.parent,records.parent)", (kind, id, parent, canonical(payload)))

    def get(self, kind: str, id: str) -> dict:
        with self.connection() as c:
            row = c.execute("SELECT payload FROM records WHERE kind=? AND id=?", (kind, id)).fetchone()
        if row is None:
            raise KeyError(f"unknown {kind}: {id}")
        return json.loads(row[0])

    def update(self, kind: str, id: str, **changes) -> dict:
        with self.connection() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT payload FROM records WHERE kind=? AND id=?", (kind, id)).fetchone()
            if row is None:
                raise KeyError(f"unknown {kind}: {id}")
            value = json.loads(row[0])
            value.update(changes)
            c.execute("UPDATE records SET payload=? WHERE kind=? AND id=?", (canonical(value), kind, id))
        return value

    def list(self, kind: str, parent: str | None = None) -> list[dict]:
        with self.connection() as c:
            if parent is None:
                rows = c.execute("SELECT payload FROM records WHERE kind=? ORDER BY rowid", (kind,)).fetchall()
            else:
                rows = c.execute("SELECT payload FROM records WHERE kind=? AND parent=? ORDER BY rowid", (kind, parent)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def emit(self, attempt_id: str, kind: str, data: dict, source: str = "framework", event_id: str | None = None):
        with self.connection() as c:
            c.execute("INSERT OR IGNORE INTO events(attempt_id,time,kind,source,data,event_id) VALUES(?,?,?,?,?,?)", (attempt_id, time.time(), kind, source, canonical(redact(data)), event_id or identity("event")))

    def events(self, attempt_id: str) -> list[dict]:
        with self.connection() as c:
            rows = c.execute("SELECT * FROM events WHERE attempt_id=? ORDER BY seq", (attempt_id,)).fetchall()
        return [dict(r) | {"data": json.loads(r["data"])} for r in rows]

    def directory(self, experiment_id: str) -> Path:
        # IDs may originate in CLI arguments: never allow path traversal.
        if not re.fullmatch(r"[A-Za-z0-9_-]+", experiment_id):
            raise ValueError("invalid experiment ID")
        path = self.root / "experiments" / experiment_id
        path.mkdir(parents=True, exist_ok=True)
        return path
