import time

import pytest

from agentexp import scheduling
from agentexp.storage import BusyError, atomic_json, manifest_lock, read_json


def index_fixture(path, **updates):
    folder = path.parent / "results" / "existing"
    index = {"source": str(path.resolve()), "created_at": time.time(), "ended": False,
             "needs_attention": False, "resume_count": 0, **updates}
    atomic_json(folder / "run.json", index)
    atomic_json(folder / "manifest.lock.json", {"frozen": True})
    return folder


def test_scheduler_prefers_original_snapshot(make_manifest, monkeypatch):
    path, config = make_manifest()
    folder = index_fixture(path)
    path.write_text("no longer valid YAML experiment", encoding="utf-8")
    seen = []
    monkeypatch.setattr(scheduling, "_resume_run", lambda f, p: (seen.append(p) or f, 0))
    monkeypatch.setattr(scheduling, "_new_run", lambda p: pytest.fail("Must resume"))
    assert scheduling.scheduled_run(path, output_root=folder.parent) == (folder, 0)
    assert seen == [{"frozen": True}]


def test_scheduler_stops_after_recovery_limit(make_manifest, monkeypatch):
    path, _ = make_manifest()
    folder = index_fixture(path, resume_count=3)
    monkeypatch.setattr(scheduling, "_resume_run", lambda *args: pytest.fail("Limit exhausted"))
    assert scheduling.scheduled_run(path)[1] == 2
    assert read_json(folder / "run.json")["needs_attention"]
    assert scheduling.scheduled_run(path)[1] == 2


def test_scheduler_does_not_retry_ended_errors(make_manifest, monkeypatch):
    path, _ = make_manifest()
    index_fixture(path, ended=True, exit_code=1)
    monkeypatch.setattr(scheduling, "_new_run", lambda p: (p, 0))
    assert scheduling.scheduled_run(path) == (path, 0)


def test_scheduler_pauses_on_cancel_and_overlap(make_manifest, monkeypatch):
    path, _ = make_manifest()
    index_fixture(path, ended=True, needs_attention=True, exit_code=130)
    monkeypatch.setattr(scheduling, "_new_run", lambda p: pytest.fail("Paused"))
    assert scheduling.scheduled_run(path)[1] == 2
    with manifest_lock(path):
        with pytest.raises(BusyError):
            scheduling.scheduled_run(path)
