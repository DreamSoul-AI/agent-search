from agentexp.storage import Store, redact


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
