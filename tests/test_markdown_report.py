"""Presentation regressions: accounting and evidence must survive rendering."""
import copy
import json

from agentexp.markdown_report import (
    block, failure, failure_facts, fmt, model_table, render_markdown,
    server_timings, terminal_error_excerpt, tool_records, verifier_evidence,
)


def test_frozen_image_is_viewable_in_report(tmp_path):
    from agentexp.markdown_report import question_markdown
    import base64
    uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aX1sAAAAASUVORK5CYII="
    question = [{"role": "user", "content": [{"type": "text", "text": "What color?"}, {"type": "image", "image": uri}]}]
    original = copy.deepcopy(question)
    markdown = "\n".join(question_markdown(question, tmp_path))
    assert "What color?" in markdown and "![题目图片]" in markdown and "base64" not in markdown
    assert next((tmp_path / "images").iterdir()).read_bytes() == base64.b64decode(uri.split(",")[1])
    assert question == original


def info(kind, payload, call_id="call-1", time=1):
    return {"event": "info", "source": "agentexp", "timestamp": "2026-01-01T00:00:00Z",
            "data": {"kind": kind, "payload": payload, "call_id": call_id, "time": time}}


def test_tool_events_deduplicate_and_distinguish_timeouts():
    events = [info("tool_call", {"name": "bash", "arguments": {"command": "test"}, "step": 1}),
              {"event": "tool", "id": "call-1", "function": "bash", "working_time": 3,
               "error": {"message": "timeout"}, "result": '{"timed_out": true}'},
              info("tool_result", {"name": "bash", "content": "attachment://result", "is_error": True}, time=5),
              info("tool_call", {"name": "think", "arguments": {}}, call_id="call-2")]
    records = tool_records(events, {"result": '{"timed_out": true}'})
    assert len(records) == 2
    assert records[0]["status"] == "timeout"
    assert records[0]["seconds"] == 3
    assert records[1]["status"] == "unknown"
    assert "attachment://" not in records[0]["result"]


def test_failure_only_uses_terminal_error_and_separates_scoring():
    row = {"status": "timeout", "success": False, "score": {"value": 0}}
    assert failure(row, "connection refused")[0] == "任务超时"
    assert failure({**row, "success": True}, "connection refused")[0] == "不适用（通过）"
    assert failure({"status": "completed", "success": False}, None)[0] == "评分判定未通过"
    assert failure({"status": "completed", "success": None, "score": {"value": 0.4}}, None)[0] == "不适用（无二值判定）"
    message = 'request (68555 tokens) exceeds the available context size (65536 tokens), try increasing it'
    category, reason = failure({"status": "error", "success": None}, message)
    assert category == "上下文容量超限" and "68,555" in reason and "3,019" in reason
    assert failure({"status": "error"}, "connectex: No connection could be made because the target machine actively refused it.")[0] == "连接或传输错误"


def test_usage_cache_and_request_speed_use_same_coverage():
    calls = [{"id": "a", "model": "local", "role": "Agent", "usage": {
        "input_tokens": 20, "input_tokens_cache_read": 80, "output_tokens": 10, "total_tokens": 110}},
        {"id": "b", "model": "local", "role": "Agent", "usage": None, "error": "broken"}]
    rows = [{"events": [{"event": "model", "uuid": "a", "working_time": 2,
                         "output": {"choices": [{}]}},
                        {"event": "model", "uuid": "b", "working_time": 100, "output": {}}]}]
    markdown = "\n".join(model_table(calls, rows))
    assert "| 100 | 80（1/2 请求） | 10 | 110 | 1/2 | 5 tokens/s（1 请求）" in markdown
    assert "不是服务端解码 TPS" in markdown


def test_fences_preserve_embedded_markdown():
    lines = block("task\n```python\nx = 1\n```\n<script>x</script>")
    assert lines[0] == "````text" and lines[-2] == "````"
    assert fmt(0.000611532) == "0.000611532"


def test_server_speed_uses_weighted_timings_and_declares_scope(tmp_path):
    (tmp_path / "services").mkdir()
    (tmp_path / "services/server.log").write_text(
        "slot prompt eval time = 1000 ms / 100 tokens\n"
        "slot        eval time = 1000 ms / 10 tokens\n"
        "slot        eval time = 9000 ms / 180 tokens\n", encoding="utf-8")
    markdown = "\n".join(server_timings(tmp_path, tmp_path / "report"))
    assert "| 解码 | 190 | 10 | 19 | 2 |" in markdown
    assert "| 预填充 | 100 | 1 | 100 | 1 |" in markdown
    assert "不能分配为逐题 TPS" in markdown


def minimal_report(root):
    manifest = {"name": "demo", "execution": {"repetitions": 1}, "variants": [{"id": "v", "agent": "test:agent",
        "model": {"type": "llama_cpp", "model_name": "local"}}], "benchmarks": [{"name": "b"}]}
    spec = {"generation": {"max_tokens": 64}, "protocol": {"tools": [], "success_values": [1], "failure_values": [0]}}
    rows = [{"sample_id": name, "epoch": 1, "status": state, "score": score, "success": success,
             "events": [], "call_ids": [], "coverage": {}, "artifacts": []}
            for name, state, score, success in [("passed", "completed", {"value": 1}, True),
                ("timeout", "timeout", {"value": 0}, False), ("error", "error", None, None),
                ("pending", "not_started", None, None)]]
    return {"created_at": 0, "runs": [{"run_id": "r", "path": str(root), "execution": {"ended": True},
        "plan": {"manifest": manifest, "benchmarks": {"b": {"sample_ids": [r["sample_id"] for r in rows]}},
                 "variants": {"v": {"benchmarks": {"b": spec}}}}}], "tables": [{"run_id": "r", "variant": "v", "benchmark": "b",
            "score_spec": spec, "rows": rows, "calls": [], "attempts": [], "metrics": {
                "tokens": {"value": None, "known_value": 123, "status": "Unknown", "reason": "missing"},
                "agent_seconds": {"value": 10, "unit": "seconds", "sample_count": 2, "coverage": 0.5}}}], "comparisons": []}


def test_full_questions_counts_evidence_and_input_immutability(tmp_path):
    report = minimal_report(tmp_path)
    before = copy.deepcopy(report)
    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets/b.json").write_text(json.dumps({"samples": [
        {"id": r["sample_id"], "input": f"Complete task for {r['sample_id']}\nwith | and ``` fences"}
        for r in report["tables"][0]["rows"]]}), encoding="utf-8")
    markdown = render_markdown(report, tmp_path / "reports/new")
    assert report == before  # Presentation must not add/change JSON fields.
    assert markdown.count("\n## ") == 2
    assert "| 有效评分 | 2 |" in markdown
    assert "| 通过 | 1 |" in markdown
    assert "| 已评分未通过 | 1 |" in markdown
    assert "| 已开始但无评分（含运行中未落盘） | 1 |" in markdown
    assert "已知量=123" in markdown
    assert "Agent 耗时（均值）" in markdown
    assert "### 对比结果" not in markdown
    for row in report["tables"][0]["rows"]:
        assert f"Complete task for {row['sample_id']}" in markdown
    assert "manifest.lock.json" in markdown and "report.json" in markdown
    assert '请求生成参数（冻结后的有效配置）' in markdown and '"max_tokens":64' in markdown.replace(' ', '')


def test_cached_details_survive_missing_native_log(tmp_path):
    from agentexp.markdown_report import sample_detail
    report = minimal_report(tmp_path)
    row = report["tables"][0]["rows"][0]
    row.update(log="missing.eval", sample_uuid="sample")
    row["detail"] = {**sample_detail(row), "final": "saved final answer"}
    markdown = render_markdown(report, tmp_path / "out")
    assert "saved final answer" in markdown
    assert "补充日志读取失败" not in markdown
    assert "冻结题目数据不可读" in markdown
    assert "#### 4. pending" in markdown


def test_context_diagnosis_records_numbers_compaction_and_scoring():
    facts = failure_facts({"status": "error", "score": None},
        'request (68555 tokens) exceeds the available context size (65536 tokens)',
        [info("compaction_started", {}, time=42)], [], {}, None, {})
    output = str(facts)
    assert all(v in output for v in ["68,555", "65,536", "3,019", "压缩期间", "未见压缩完成", "不能按官方 0 分"])
    assert "需要进一步检查调用链" in output
    error = 'ModelGenerateError(Request:' + 'irrelevant request content' * 200 + 'BadRequestError("context exceeded"))'
    assert terminal_error_excerpt(error) == 'BadRequestError("context exceeded"))'


def test_verifier_assertions_are_read_from_sample_trial_only(tmp_path):
    trial = tmp_path / "artifacts" / "ab-tb-exact" / "ab-tb-exact"
    (trial / "verifier").mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({"verifier_result": {"rewards": {"reward": 0}}}))
    (trial / "verifier/ctrf.json").write_text(json.dumps({"results": {
        "summary": {"tests": 2, "passed": 1, "failed": 1},
        "tests": [{"name": "correct_edges", "status": "failed", "message": "assertion failed",
                   "trace": "test source\n> assert actual == expected\nE AssertionError: reversed edge M -> R\nE expected R -> M"},
                  {"name": "file_exists", "status": "passed"}]}}))
    evidence = verifier_evidence(tmp_path, {"sandbox_artifacts": "artifacts/ab-tb-exact"})
    assert evidence["summary"]["failed"] == 1
    assert len(evidence["tests"]) == 1
    assert "reversed edge M -> R" in evidence["tests"][0]["assertion"]
    assert "expected R -> M" in evidence["tests"][0]["assertion"]
    assert len(evidence["paths"]) == 2
    assert "issue" in verifier_evidence(tmp_path, {"sandbox_artifacts": "../outside"})


def test_success_and_unstarted_do_not_show_failure_or_empty_attempts(tmp_path):
    report = minimal_report(tmp_path)
    markdown = render_markdown(report, tmp_path / "out")
    passed = markdown.split("#### 1. passed")[1].split("#### 2.")[0]
    pending = markdown.split("#### 4. pending")[1].split("### Evidence")[0]
    for section in [passed, pending]:
        assert "失败原因" not in section and "失败分类" not in section
        assert "尝试历史" not in section
    assert "模型调用与 Token" not in pending
    only_passed = minimal_report(tmp_path)
    only_passed["tables"][0]["rows"] = only_passed["tables"][0]["rows"][:1]
    assert "失败分类汇总" not in render_markdown(only_passed, tmp_path / "out")


def test_timeout_keeps_limit_last_operation_and_test_failure_separate():
    row = {"status": "timeout", "score": {"value": 0}, "success": False}
    facts = failure_facts(row, None, [], [{"id": "tool42", "name": "bash", "time": "now",
        "arguments": "Rscript run_test.R", "status": "unknown"}], {}, {"type": "time", "limit": 900},
        {"tests": [{"name": "test_missing_output"}], "exception": {"exception_message": "timed out after 900 seconds"}})
    output = str(facts)
    assert all(v in output for v in ["900", "Rscript run_test.R", "tool42", "test_missing_output", "官方得分为 0"])
    assert "Rscript 导致超时" not in output


def test_setup_stage_survives_long_exception_and_missing_calls(tmp_path):
    facts = failure_facts({"status": "error"}, "RuntimeError: harbor setup failed: " + "details " * 1000 +
        "dial tcp 127.0.0.1:7897: connectex: No connection could be made because the target machine actively refused it.",
        [], [], {}, None, {})
    assert "环境准备" in str(facts) and "127.0.0.1:7897" in str(facts)
    assert "未记录 Agent 工具调用" not in str(facts)
    report = minimal_report(tmp_path)
    markdown = render_markdown(report, tmp_path / "out")
    assert "没有已记录的模型调用" in markdown
    assert "没有已记录的工具调用" in markdown
    assert "| API 费用（沿用现有计价规则） | 未采集或未知 |" in markdown
