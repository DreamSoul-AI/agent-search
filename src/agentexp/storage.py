from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from filelock import FileLock, Timeout

from agentexp.config import ConfigurationError, load_entry


class BusyError(RuntimeError):
    pass


class CleanupError(RuntimeError):
    pass


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(path: str | Path) -> str:
    root = Path(path)
    files = {}
    for item in sorted(root.rglob("*")):
        if item.is_symlink():
            raise ConfigurationError(f"Snapshots cannot contain symbolic links: {item}")
        if item.is_file():
            files[item.relative_to(root).as_posix()] = file_hash(item)
    return digest(files)


def entry_fingerprint(entry: str) -> dict:
    obj = load_entry(entry)
    source = inspect.getsourcefile(inspect.unwrap(obj))
    return {"entry": entry, "source_sha256": file_hash(source) if source else None}


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path: str | Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as out:
            json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        for attempt in range(7):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as exc:
                # Windows readers/scanners can briefly deny rename even though
                # both files are writable. Keep the old file intact and retry
                # the atomic operation; never fall back to truncating it.
                if os.name != "nt" or getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 6:
                    raise
                time.sleep(0.01 * 2**attempt)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def manifest_lock(source: str | Path):
    # Machine-local, independent of output.root and shared by run/resume/schedule.
    key = hashlib.sha256(os.path.normcase(str(Path(source).resolve())).encode()).hexdigest()
    directory = Path(tempfile.gettempdir()) / "agentexp-locks"
    directory.mkdir(exist_ok=True)
    lock = FileLock(directory / f"{key}.lock", timeout=0)
    try:
        lock.acquire()
    except Timeout as exc:
        raise BusyError("This manifest is already running") from exc
    try:
        yield lock
    finally:
        lock.release()


def redact(value, secrets=()):
    if isinstance(value, dict):
        return {k: "[REDACTED]" if re.fullmatch(r"(?i)(api_key|authorization|password|secret|access_token)", str(k)) else redact(v, secrets) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v, secrets) for v in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
    return value


def unique_directory(root: Path, prefix: str = "") -> Path:
    from datetime import datetime, timezone
    path = root / f"{prefix}{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid4().hex[:10]}"
    path.mkdir(parents=True, exist_ok=False)
    return path
