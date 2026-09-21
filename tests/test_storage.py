from agentexp.storage import Store, redact


def test_concurrent_first_open_uses_one_wal_initialization(tmp_path):
    import subprocess
    import sys
    root = tmp_path / "shared-ledger"
    code = "from agentexp.storage import Store; import sys; s=Store(sys.argv[1]); s.put('test',sys.argv[2],{'ok':True})"
    processes = [subprocess.Popen([sys.executable, "-c", code, str(root), str(i)],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE) for i in range(8)]
    for process in processes:
        _, error = process.communicate(timeout=40)
        assert process.returncode == 0, error.decode(errors="replace")
    assert len(Store(root).list("test")) == 8


def test_opaque_recovery_state_roundtrips_without_redaction_corruption(tmp_path):
    store = Store(tmp_path)
    initial = {"secret": "agent-owned memory", "nested": {"access_token": "opaque benchmark state"}}
    store.put("attempt", "a", {"id": "a", "input_state": initial})
    store.update("attempt", "a", output_state=initial)
    assert store.get("attempt", "a")["input_state"] == initial
    assert store.get("attempt", "a")["output_state"] == initial
    store.emit("a", "state_snapshot", initial)
    assert store.events("a")[0]["data"]["secret"] == "[REDACTED:field-v1]"
    report_copy = redact(store.get("attempt", "a"))
    assert report_copy["output_state"]["secret"] == "[REDACTED:field-v1]"
    assert store.get("attempt", "a")["output_state"] == initial
