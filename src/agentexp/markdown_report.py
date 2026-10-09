"""Human-readable presentation of existing evidence; never changes report JSON.

No Agent, benchmark factory, model service or metric plugin is executed here.
Sample details are extracted once alongside statistics from the native logs.
"""
from __future__ import annotations

import html
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


from agentexp.metrics import usage_and_cost
from agentexp.storage import canonical, read_json


UNKNOWN = "未采集或未知"
STATES = {"completed": "正常结束", "error": "错误结束", "timeout": "任务超时",
          "limit": "达到其他预算", "cancelled": "取消", "interrupted": "中断", "not_started": "未开始"}


def text(value):
    if value is None:
        return UNKNOWN
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=2, default=str)
    return str(value)


def cell(value):
    return html.escape(text(value), quote=False).replace("|", "&#124;").replace("\r", "").replace("\n", "<br>")


def table(headers, rows):
    return ["| " + " | ".join(map(cell, headers)) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(map(cell, row)) + " |" for row in rows], ""]


def block(value, language="text"):
    content = text(value)
    fence = "`" * max(3, 1 + max((len(m[0]) for m in re.finditer(r"`+", content)), default=0))
    return [fence + language, content, fence, ""]


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def fmt(value):
    if not number(value):
        return text(value)
    return f"{value:,.0f}" if value == int(value) else f"{value:.6g}"


def timestamp(value):
    if value is None:
        return UNKNOWN
    if number(value):
        return datetime.fromtimestamp(value, timezone.utc).isoformat(timespec="seconds")
    return str(value)


def excerpt(value, limit=1200):
    content = text(value)
    return content if len(content) <= limit else content[:limit // 2] + "\n…（中间省略，完整内容见 Evidence）…\n" + content[-limit // 2:]


def link(path, destination, label=None):
    path = Path(path).resolve()
    try:
        target = Path(os.path.relpath(path, destination)).as_posix()
    except ValueError:
        target = path.as_uri()
    target = target.replace("<", "%3C").replace(">", "%3E")
    label = html.escape(str(label or path.name), quote=False).replace("[", "&#91;").replace("]", "&#93;")
    return f"[{label}](<{target}>)"


def resolve(value, attachments):
    # Resolve only the fields being displayed, never expand every model input.
    if isinstance(value, str) and value.startswith("attachment://"):
        return attachments.get(value.removeprefix("attachment://"), "未能解析附件：" + value)
    if isinstance(value, list):
        return [resolve(v, attachments) for v in value]
    if isinstance(value, dict):
        return {k: resolve(v, attachments) for k, v in value.items()}
    return value


def content_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(content_text(v) for v in value)
    if isinstance(value, dict):
        return value.get("text") or text(value)
    return text(value)


def question_markdown(value, destination):
    """Make frozen multimodal questions readable without fetching resources."""
    if isinstance(value, list):
        return [line for part in value for line in question_markdown(part, destination)]
    if isinstance(value, dict):
        if "role" in value:
            return [f"**{cell(value['role'])}**", "", *question_markdown(value.get("content", ""), destination)]
        if value.get("type") == "image":
            import hashlib
            from agentexp.agents.media import decode_image
            try:
                data, extension = decode_image(value["image"])
            except ValueError:
                return block("图片引用：" + str(value.get("image", "")))
            path = destination / "images" / (hashlib.sha256(data).hexdigest() + extension)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return [f"![题目图片](<images/{path.name}>)", ""]
        if value.get("type") == "text":
            return block(value["text"])
    return block(content_text(value))


def tool_records(events, attachments=None):
    """Native ToolEvents and adapter info events describe the same call IDs."""
    attachments = attachments or {}
    records = {}
    for event in events:
        if event.get("event") == "tool":
            key = event.get("id") or event.get("uuid")
            if not key:
                continue
            record = records.setdefault(key, {"id": key})
            record.update(name=event.get("function"), arguments=resolve(event.get("arguments"), attachments),
                          result=resolve(event.get("result"), attachments), error=resolve(event.get("error"), attachments),
                          seconds=event.get("working_time"), time=event.get("timestamp"),
                          status="unknown" if event.get("pending") else "failed" if event.get("error") or event.get("failed") else "succeeded")
        elif event.get("event") == "info" and event.get("source") == "agentexp":
            data = event.get("data", {})
            if data.get("kind") not in {"tool_call", "tool_result"} or not data.get("call_id"):
                continue
            payload = resolve(data.get("payload", {}), attachments)
            record = records.setdefault(data["call_id"], {"id": data["call_id"], "status": "unknown"})
            record["name"] = payload.get("name")
            record["step"] = payload.get("step")
            if data["kind"] == "tool_call":
                record.update(arguments=payload.get("arguments"), start=data.get("time"), time=event.get("timestamp"))
            else:
                record.update(result=payload.get("content"), end=data.get("time"),
                              status="failed" if payload.get("is_error") else "succeeded")
    for record in records.values():
        if record.get("seconds") is None and number(record.get("start")) and number(record.get("end")):
            record["seconds"] = max(0, record["end"] - record["start"])
        result = record.get("result")
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except (ValueError, TypeError):
                result = None
        if isinstance(result, dict) and result.get("timed_out") is True:
            record["status"] = "timeout"
        for key in ("arguments", "result", "error"):
            if key in record:
                record[key] = excerpt(record[key], 700)
    return list(records.values())


def failure(row, error):
    """Classify direct terminal evidence, not arbitrary text in Agent tool output."""
    if row.get("success") is True:
        return "不适用（通过）", "存在工具错误或预算终止时，仍与评分结果分别展示。"
    state = row.get("status")
    if state == "not_started":
        return "未开始", "没有本轮执行结果。"
    if state in {"timeout", "limit", "cancelled", "interrupted"}:
        return STATES[state], "终止方式由原始运行记录确认；更深层原因未自动推断。"
    # Exception messages can contain entire requests. Match only the terminal tail.
    tail = (error or "")[-5000:]
    context = re.search(r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)", tail)
    if context:
        used, capacity = map(int, context.groups())
        return "上下文容量超限", f"模型请求包含 {used:,} Token，服务端窗口为 {capacity:,} Token，超出 {used - capacity:,} Token，请求被拒绝。"
    patterns = [
                (r"(?:ConnectionRefusedError|ReadError|ConnectError|WinError 10061|connection refused|connectex: No connection could be made)[^\n]{0,220}", "连接或传输错误"),
                (r"(?:WinError 206|filename or extension is too long)[^\n]{0,220}", "路径或命令长度错误")]
    for pattern, category in patterns:
        match = re.search(pattern, tail, re.I)
        if match:
            return category, match[0]
    if state == "error":
        return "执行错误（原因未确定）", "仅确认执行错误；具体异常见下方原文，未自动归因。"
    if row.get("success") is False:
        return "评分判定未通过", "官方评分判定未通过；不能仅从分数推断 Agent 的根本原因。"
    if row.get("score") is not None:
        return "不适用（无二值判定）", "评分协议未将本分数映射为通过或未通过，不将其自动分类为失败。"
    return "原因未确定", "无可用通过判定；请结合评分协议及原始证据。"


def assertion_excerpt(test):
    """Keep actual failed assertions, not the generic CTRF failure message."""
    trace = test.get("trace") or test.get("message") or "未保存断言详情"
    lines = trace.splitlines()
    relevant = [line for line in lines if re.match(r"^(?:E\s|>\s|.*:\d+:\s*\w*Error)", line)]
    return excerpt("\n".join(relevant) if relevant else trace, 2500)


def terminal_error_excerpt(error):
    """An API exception may embed the whole request before the actual error."""
    if not error:
        return None
    tail = error[-5000:]
    causes = list(re.finditer(r"(?:BadRequestError|ReadError|ConnectError|ConnectionRefusedError)\(", tail))
    if causes:
        return excerpt(tail[causes[-1].start():], 1600)
    return excerpt(error, 3000)


def verifier_evidence(root, metadata):
    """Follow the sample's exact Harbor artifact path; never join trials by title.

    This reads saved verifier output only and does not run the benchmark scorer.
    Other benchmarks still expose their native Score explanation and metadata.
    """
    relative = metadata.get("sandbox_artifacts")
    if not relative:
        return {}
    root = Path(root).resolve()
    directory = (root / relative).resolve()
    if not directory.is_relative_to(root / "artifacts"):
        return {"issue": "官方评分产物路径不在本次运行 artifacts 内，未读取"}
    trial = directory / directory.name
    result = trial / "result.json"
    evidence = {"paths": []}
    try:
        if result.is_file():
            data = read_json(result)
            evidence.update(exception=data.get("exception_info"), verifier=data.get("verifier"),
                            rewards=data.get("verifier_result"))
            evidence["paths"].append(str(result.relative_to(root)))
        ctrf = trial / "verifier" / "ctrf.json"
        if ctrf.is_file():
            data = read_json(ctrf)["results"]
            evidence["summary"] = data.get("summary", {})
            evidence["tests"] = [{"name": t.get("name"), "status": t.get("status"),
                                   "assertion": assertion_excerpt(t)} for t in data.get("tests", [])
                                  if t.get("status") in {"failed", "error"}]
            evidence["paths"].append(str(ctrf.relative_to(root)))
        stdout = trial / "verifier" / "test-stdout.txt"
        if stdout.is_file():
            evidence["paths"].append(str(stdout.relative_to(root)))
            if not evidence.get("tests"):
                evidence["stdout"] = excerpt(stdout.read_text(encoding="utf-8", errors="replace"), 3000)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        evidence["issue"] = f"官方评分明细读取失败：{type(exc).__name__}: {exc}"
    return evidence


def failure_facts(row, error, events, tools, metadata, limit, verifier):
    """Explain observed failure sequence; keep uncertain causality explicit."""
    if row.get("success") is True or row.get("status") == "not_started":
        return []
    if row.get("success") is None and row.get("score") is not None and row.get("status") == "completed":
        return []
    category, reason = failure(row, error)
    facts = [("失败分类", category)]
    tail = (error or "")[-5000:]
    notes = [e["data"] for e in events if e.get("event") == "info" and e.get("source") == "agentexp"]
    compaction = [n for n in notes if n.get("kind") in {"compaction_started", "compaction_completed"}]
    if "harbor setup failed" in (error or "")[:600]:
        facts.append(("发生阶段", "环境准备；Harbor 启动任务环境时失败"))
    elif compaction and compaction[-1]["kind"] == "compaction_started":
        facts.append(("发生阶段", f"上下文压缩期间；{timestamp(compaction[-1].get('time'))} 有压缩开始记录，之后未见压缩完成记录"))
    elif row.get("status") == "timeout":
        facts.append(("发生阶段", "任务执行达到时间限制"))
    elif row.get("score") is not None:
        facts.append(("发生阶段", "官方验证已有评分结果"))
    else:
        facts.append(("最后可定位阶段", "已有 Agent 工具调用" if tools else "未记录 Agent 工具调用；不能仅凭此判断是否已经进入 Agent"))
    if category == "上下文容量超限":
        facts.append(("直接原因", reason))
        if compaction and compaction[-1]["kind"] == "compaction_started":
            facts.append(("仍不能确定", "压缩流程为什么未避免超限，需要进一步检查调用链；现有记录不能证明具体实现缺陷"))
    elif row.get("status") in {"timeout", "limit", "cancelled", "interrupted"}:
        exception = verifier.get("exception") or {}
        if exception.get("exception_message"):
            facts.append(("终止记录", exception["exception_message"]))
        if limit:
            facts.append(("触发的限制", limit))
        elif metadata.get("sandbox_agent_timeout"):
            facts.append(("本题 Agent 时限", f"{metadata['sandbox_agent_timeout']} 秒（冻结题目配置）"))
        if tools:
            last = tools[-1]
            facts.append(("终止前最后一次工具操作", f"{last.get('time')} / {last.get('name')} / 调用 {last['id']}\n{last.get('arguments')}\n状态：{last.get('status')}"))
        pending = [e for e in events if e.get("event") == "model" and e.get("pending")]
        if pending:
            facts.append(("未完成模型请求", f"{pending[-1].get('timestamp')} / {pending[-1].get('model')} / 事件 {pending[-1].get('uuid')}"))
    elif category == "连接或传输错误":
        endpoint = re.search(r"(?:connecting to|dial tcp) ([^ :\s]+:\d+)", tail)
        if endpoint and ("refused" in tail.lower() or "10061" in tail):
            facts.append(("直接原因", f"连接 {endpoint[1]} 被拒绝；" + ("Docker 拉取镜像失败，任务环境未能准备完成。" if "docker" in tail.lower() else "请求未能建立连接。")))
        elif "ReadError" in tail:
            facts.append(("直接原因", "读取模型响应时出现 ReadError，当前调用无法正常完成；异常本身未说明连接断开的上游原因。"))
        else:
            facts.append(("直接错误", excerpt(reason, 700)))
    elif error:
        facts.append(("直接异常", excerpt(tail, 1400)))
    tests = verifier.get("tests", [])
    if tests:
        failures = []
        for test in tests:
            assertion = test.get("assertion", "")
            message = next((line.strip()[1:].strip() for line in assertion.splitlines()
                            if re.match(r"^E\s+.*(?:Error|Exception)", line)), "")
            failures.append(test["name"] + ("：" + message if message else ""))
        facts.append(("官方检查未通过项", "\n".join(failures)))
    elif row.get("success") is False:
        score = row.get("score") or {}
        facts.append(("评分记录", f"分数 {text(score.get('value'))}；{score.get('explanation') or '未提供评分解释'}"))
        facts.append(("证据缺口", "未保存结构化失败断言，已保存的验证输出见下方" if verifier.get("stdout") else
                      "没有可读取的具体失败断言；本报告不能据此判断哪一项产物要求未满足"))
    facts.append(("结果影响", "未获得有效官方评分，不能按官方 0 分统计" if row.get("score") is None else
                  f"官方得分为 {text(row['score'].get('value'))}；执行终止方式与该评分分开记录"))
    return facts


def sample_detail(row, sample=None, root=None):
    attachments = sample.attachments if sample else {}
    events = row.get("events", [])
    error = sample.error.message if sample and sample.error else None
    if not error:
        errors = [resolve(e.get("error"), attachments) for e in events if e.get("event") == "error"]
        if errors:
            error = errors[-1].get("message") if isinstance(errors[-1], dict) else text(errors[-1])
    tools = tool_records(events, attachments)
    metadata = sample.metadata if sample else {}
    verifier = verifier_evidence(root, metadata) if root else {}
    limit = sample.limit.model_dump(mode="json") if sample and sample.limit else None
    speeches = []
    for e in events:
        data = e.get("data", {}) if e.get("source") == "agentexp" else {}
        if data.get("kind") == "agent_speech":
            speeches.append(content_text(resolve(data.get("payload", {}).get("content"), attachments)))
    final = content_text(resolve(sample.output.completion, attachments)) if sample and sample.output and sample.output.completion else None
    system = []
    if sample:
        system = [content_text(resolve(m.content, attachments)) for m in sample.messages if m.role == "system"]
    if not system:
        first_model = next((e for e in events if e.get("event") == "model"), {})
        system = [content_text(resolve(m.get("content"), attachments)) for m in first_model.get("input", [])
                  if isinstance(m, dict) and m.get("role") == "system"]
    return {"input": content_text(resolve(sample.input, attachments)) if sample else None,
            "started": sample.started_at if sample else None, "ended": sample.completed_at if sample else None,
            "error": terminal_error_excerpt(error), "failure": failure(row, error),
            "failure_facts": failure_facts(row, error, events, tools, metadata, limit, verifier), "verifier": verifier,
            "tools": tools, "final": final, "speeches": speeches, "system": system}


def details_for(unit):
    return {(canonical(row["sample_id"]), row["epoch"]):
            row["detail"] if "detail" in row else sample_detail(row) for row in unit["rows"]}


def metric_display(metric):
    parts = [fmt(metric.get("value")) if metric.get("value") is not None else str(metric.get("status", UNKNOWN))]
    for key, label in (("known_value", "已知量"), ("subset_value", "有效子集值"),
                       ("coverage", "覆盖率"), ("sample_count", "样本量"),
                       ("numerator", "分子"), ("denominator", "分母")):
        if key in metric:
            parts.append(f"{label}={fmt(metric[key])}")
    if metric.get("reason"):
        parts.append(str(metric["reason"]))
    return "；".join(parts)


def model_table(calls, rows):
    if not calls:
        return ["没有已记录的模型调用；若观测不完整，不能将用量或费用认定为零。", ""]
    groups = defaultdict(list)
    events = {e.get("uuid"): e for r in rows for e in r.get("events", []) if e.get("event") == "model"}
    durations = {key: e.get("working_time") for key, e in events.items()}
    for call in calls:
        groups[(call.get("model"), call.get("role"))].append(call)
    output = []
    for (model, role), items in groups.items():
        measured = [c for c in items if c.get("usage")]
        total = sum(c["usage"].get("total_tokens", 0) for c in measured)
        out = sum(c["usage"].get("output_tokens", 0) for c in measured)
        cached = [c["usage"]["input_tokens_cache_read"] for c in measured if number(c["usage"].get("input_tokens_cache_read"))]
        # Inspect providers differ on whether input_tokens includes cached input.
        # Total minus output gives the inclusive input without double counting.
        paired = [c for c in measured if number(durations.get(c["id"])) and durations[c["id"]] > 0]
        seconds = sum(durations[c["id"]] for c in paired)
        speed = sum(c["usage"]["output_tokens"] for c in paired) / seconds if seconds else None
        errors = sum(bool(c.get("error") or events.get(c["id"], {}).get("output", {}).get("error")) for c in items)
        successes = sum(bool(events.get(c["id"], {}).get("output", {}).get("choices")) and
                        not c.get("error") and not events.get(c["id"], {}).get("output", {}).get("error") for c in items)
        output.append([model, role, len(items), successes, errors, len(items) - errors - successes, sum(c.get("retries", 0) for c in items),
                       fmt(total - out), f"{fmt(sum(cached))}（{len(cached)}/{len(items)} 请求）" if cached else UNKNOWN,
                       fmt(out), fmt(total), f"{len(measured)}/{len(items)}",
                       f"{fmt(speed)} tokens/s（{len(paired)} 请求）" if speed is not None else UNKNOWN])
    return table(["模型", "角色", "已记录调用", "成功响应", "有错误记录", "无响应或未知", "记录的重试", "已知输入 Token（含缓存）",
                  "缓存命中 Token", "已知输出 Token", "已知总 Token", "用量覆盖", "客户端请求输出速度"], output) + [
        "仅汇总已记录调用。无错误字段不保证请求完整成功；中断或未观测请求不能计作零消耗。"
        "速度采用同覆盖输出 Token / 请求工作时间之和，包含客户端等待，不是服务端解码 TPS。", ""]


def tools_table(records, names=()):
    if not records:
        return ["没有已记录的工具调用；是否完整观测见本题覆盖记录。", ""]
    groups = defaultdict(list)
    for name in names:
        groups[name] = []
    for r in records:
        groups[r.get("name") or UNKNOWN].append(r)
    result = []
    for name, items in groups.items():
        states = Counter(r["status"] for r in items)
        durations = [r["seconds"] for r in items if number(r.get("seconds"))]
        result.append([name, len(items), states["succeeded"], states["failed"], states["timeout"], states["unknown"],
                       fmt(sum(durations)) if durations else UNKNOWN, f"{len(durations)}/{len(items)}"])
    return table(["Tool", "已记录调用", "成功", "失败（不含超时）", "超时", "无返回/未知", "日志耗时合计（秒）", "耗时覆盖"], result) + [
        "按调用 ID 合并原生与适配器事件，避免重复计数。日志耗时可能含调度开销；工具成功不代表题目通过。"
        "认知工具返回时间不等于其后续模型耗时。", ""]


def frozen_dataset(root, benchmark):
    path = root / "datasets" / f"{benchmark}.json"
    try:
        data = read_json(path)
        return {canonical(s["id"]): s for s in data["samples"]}, None
    except (OSError, ValueError, KeyError) as exc:
        return {}, f"冻结题目数据不可读：{type(exc).__name__}: {exc}"


def server_timings(root, destination):
    """Read llama.cpp timing lines as service-scoped observations, not sample TPS."""
    lines = []
    pattern = re.compile(r"(?P<phase>prompt eval|(?<!prompt )eval) time\s*=\s*([\d.]+) ms\s*/\s*(\d+) tokens")
    for path in sorted((root / "services").glob("*.log")):
        totals = defaultdict(lambda: [0, 0.0, 0])
        try:
            with path.open(encoding="utf-8", errors="replace") as source:
                for line in source:
                    match = pattern.search(line)
                    if match:
                        entry = totals[match["phase"]]
                        entry[0] += int(match[3])
                        entry[1] += float(match[2]) / 1000
                        entry[2] += 1
        except OSError as exc:
            lines += ["服务日志不可读：" + cell(f"{path.name}: {exc}"), ""]
            continue
        if totals:
            lines += ["**推理服务速度：" + cell(path.name) + "**", ""]
            lines += table(["阶段", "已记录 Token", "已记录秒数", "加权 TPS", "计时记录数"], [
                ("预填充" if phase == "prompt eval" else "解码", fmt(tokens), fmt(seconds),
                 fmt(tokens / seconds) if seconds > 0 else UNKNOWN, count)
                for phase, (tokens, seconds, count) in totals.items()])
            lines += ["范围为该服务日志内全部计时记录，可能包含中断请求；不能分配为逐题 TPS，"
                      "也不与 API 用量混算。计算公式：同阶段 Token 合计 / 秒数合计。", "",
                      "Evidence：" + link(path, destination, "模型服务原始计时日志"), ""]
    return lines


def configuration(run, tables, destination):
    plan = run["plan"]
    manifest = plan["manifest"]
    index = run["execution"]
    root = Path(run["path"])
    lines = [f"### {cell(manifest.get('name', run['run_id']))} / {cell(run['run_id'])}", ""]
    lines += table(["项目", "配置"], [
        ("开始 / 结束时间（UTC）", f"{timestamp(index.get('created_at'))} / {timestamp(index.get('ended_at'))}"),
        ("执行状态 / 是否结束", f"{index.get('status', UNKNOWN)} / {index.get('ended', False)}"),
        ("框架代码指纹", plan.get("framework_sha256")),
        ("执行设置", manifest.get("execution")), ("每题状态策略", manifest.get("state_policy")),
        ("人工介入策略", manifest.get("intervention")), ("费用范围与计价", {"cost": manifest.get("cost"), "billing": plan.get("billing")}),
        ("操作系统 / CPU / 内存 / GPU / 峰值资源", "未保存专用硬件快照；不以生成报告时的机器状态替代实验环境")])
    for variant in manifest.get("variants", []):
        snapshot = plan.get("variants", {}).get(variant["id"], {})
        lines += [f"**Agent 与模型：{cell(variant['id'])}**", ""]
        lines += table(["项目", "配置"], [("Agent 范式 / 入口", variant.get("agent")),
            ("Agent 参数", variant.get("agent_params")), ("适配器版本指纹", snapshot.get("adapter_fingerprints")),
            ("模型与推理框架配置", variant.get("model")), ("生成参数基础配置（各基准有效配置见下）", snapshot.get("generation", variant.get("generation"))),
            ("模型权重 / 推理服务指纹", {k: snapshot.get(k) for k in ("model_sha256", "server_sha256")}),
            ("工具工厂与配置", variant.get("tools"))])
        for unit in tables:
            if unit["variant"] != variant["id"]:
                continue
            spec = unit["score_spec"]
            tools = spec.get("protocol", {}).get("tools", [])
            lines += [f"**Benchmark：{cell(unit['benchmark'])}**", ""]
            bench = next((b for b in manifest.get("benchmarks", []) if b["name"] == unit["benchmark"]), {})
            lines += table(["项目", "配置"], [("数据来源、版本与选题", bench),
                ("请求生成参数（冻结后的有效配置）", spec["generation"]),
                ("本次题数 / 每题轮数", f"{len(plan['benchmarks'][unit['benchmark']]['sample_ids'])} / {manifest['execution']['repetitions']}"),
                ("原始 Benchmark 全量题数", "未独立记录；上述数量是本次冻结题目数量"),
                ("数据指纹", unit.get("dataset_sha256")), ("评分器 / 主指标 / 归约", {k: spec.get(k) for k in ("scorer", "metric", "reducer", "unit", "task_version")}),
                ("通过值 / 未通过值", {k: spec.get("protocol", {}).get(k) for k in ("success_values", "failure_values")})])
            lines += table(["Tool", "用途", "参数定义"], [(t["name"], t.get("description"), t.get("parameters")) for t in tools])
    lines += ["**完整冻结实验配置**", "", *block(manifest, "json"), "**实验依赖版本**", "", *block(plan.get("versions"), "json")]
    for service in run.get("model_services", []):
        lines += ["**已记录推理服务配置**", "", *block({k: service.get(k) for k in
                  ("server_sha256", "arguments", "cache_policy", "load_seconds", "properties")}, "json")]
    lines += ["配置证据：" + link(root / "manifest.lock.json", destination) + "；" + link(root / "run.json", destination), ""]
    return lines


def sample_section(row, detail, sample, calls, run, unit, destination, ordinal):
    root = Path(run["path"])
    spec = unit["score_spec"]
    lines = [f"#### {ordinal}. {cell(row['sample_id'])} · 第 {row['epoch']} 轮", "", "**题目（冻结正文）**", ""]
    question = sample.get("input") if "input" in sample else detail.get("input")
    lines += question_markdown(question, destination)
    if sample.get("files") or sample.get("choices"):
        lines += ["输入文件 / 选项：", "", *block({k: sample.get(k) for k in ("files", "choices")}, "json")]
    if sample.get("metadata"):
        lines += ["题目元数据（包含已记录的类别、时间限制等）：", "", *block(sample["metadata"], "json")]
    score = row.get("score")
    passed = "通过" if row.get("success") is True else "未通过" if row.get("success") is False else "无通过判定"
    lines += ["**运行与评分**", ""]
    lines += table(["项目", "记录"], [("开始 / 结束（UTC）", f"{timestamp(detail.get('started'))} / {timestamp(detail.get('ended'))}"),
        ("终止方式", STATES.get(row["status"], row["status"])), ("尝试 ID", row.get("attempt_id")),
        ("官方评分 / 通过判定", f"{text(score.get('value')) if score else '无评分'} / {passed}"),
        ("评分依据", score.get("explanation") if score else "没有有效评分记录，不能填作官方 0 分"),
        ("观测覆盖", row.get("coverage")),
        ("人工介入记录", row.get("interventions") or "没有已记录介入事件，完整性见观测覆盖")])
    if row.get("scores"):
        lines += ["全部官方评分：", "", *block(row["scores"], "json")]
    if row.get("scoring_status") == "unscored":
        lines += ["该任务没有本地评分器；正常完成且无评分，不代表执行失败或官方 0 分。", ""]
    if detail.get("read_issue"):
        lines += [cell(detail["read_issue"]), ""]
    if row["status"] == "not_started":
        return lines + ["本轮未开始，没有调用、用量、耗时或失败结论。", "",
                        "Evidence：" + link(root / "run.json", destination, "运行状态记录"), "", "---", ""]
    if detail.get("failure_facts") and not (row.get("scoring_status") == "unscored" and row["status"] == "completed"):
        lines += ["**失败原因与证据**", "", *table(["项目", "具体记录"], detail["failure_facts"])]
    verifier = detail.get("verifier", {})
    if verifier.get("summary"):
        summary = verifier["summary"]
        lines += ["**官方测试结果**", "", *table(["检查数", "通过", "未通过", "跳过", "其他/待定"], [
            (summary.get("tests"), summary.get("passed"), summary.get("failed"), summary.get("skipped"),
             (summary.get("other") or 0) + (summary.get("pending") or 0))])]
    if row.get("success") is not True:
        for test in verifier.get("tests", []):
            lines += ["未通过检查：" + cell(test["name"]), "", *block(test["assertion"])]
        if verifier.get("stdout") and row.get("success") is False:
            lines += ["官方验证输出摘录：", "", *block(verifier["stdout"])]
    if verifier.get("issue"):
        lines += [cell(verifier["issue"]), ""]
    if score and any(k not in {"rewards"} for k in (score.get("metadata") or {})):
        lines += ["评分补充数据：", "", *block(score["metadata"], "json")]
    if score and score.get("history"):
        lines += ["评分历史：", "", *block(score["history"], "json")]
    if detail.get("error"):
        lines += ["关键异常原文摘录（完整异常见 Evidence）：", "", *block(detail["error"])]
    lines += ["**模型调用与 Token**", "", *model_table(calls, [row])]
    lines += ["**各 Tool 调用**", "", *tools_table(detail["tools"], [t["name"] for t in spec.get("protocol", {}).get("tools", [])])]
    model = next(v["model"] for v in run["plan"]["manifest"]["variants"] if v["id"] == unit["variant"])
    local = f"openai-api/agentexp/{model['model_name']}" if model.get("type") == "llama_cpp" else None
    _, cost = usage_and_cost(calls, run["plan"].get("billing"), local)
    complete = row.get("coverage", {}).get("model_calls", {}).get("status") == "complete" and row["status"] != "interrupted"
    lines += ["**耗时、TPS 与费用**", ""]
    lines += table(["指标", "值 / 说明"], [(name, fmt(row[key]) + " 秒" if number(row.get(key)) else UNKNOWN) for key, name in (
        ("total_seconds", "本题总耗时"), ("setup_seconds", "环境准备"), ("agent_seconds", "Agent 执行"), ("scoring_seconds", "官方评分"))] + [
        ("模型解码 TPS", "未记录可可靠关联到本题的服务端解码时间；不使用客户端速度替代"),
        ("API 费用（沿用现有计价规则）", UNKNOWN if not calls and not complete else metric_display(cost) + ("" if complete else "；观测不完整，仅为已记录调用费用")),
        ("费用按角色拆分", cost.get("by_role") if calls or complete else UNKNOWN), ("硬件、电力与其他成本", "未采集；本地无 API 账单不等于零运行成本")])
    steps = {r.get("step") for r in detail["tools"] if r.get("step") is not None}
    lines += [f"工具事件涉及 {len(steps)} 个不同步骤编号（仅代表已记录工具步骤，不冒充全部推理步骤）。" if steps else
              "Agent 步骤编号未记录；不以工具次数代替步骤数。", ""]
    lines += ["**Agent 执行过程**", "", "以下按日志顺序展示所有已记录工具调用的操作与结果摘录，不生成未经验证的行为推断。", ""]
    lines += table(["步骤 / 时间", "Tool / 调用 ID", "操作摘录", "状态 / 结果摘录"], [
        (f"{r.get('step', '—')} / {r.get('time', UNKNOWN)}", f"{r.get('name')} / {r['id']}", r.get("arguments"),
         f"{r['status']} / {r.get('result', UNKNOWN)}") for r in detail["tools"]])
    if detail["speeches"]:
        lines += ["Agent 发给用户的消息（不等同于任务结束）：", "", *block("\n\n".join(detail["speeches"]))]
    lines += ["最终输出（日志所记录）：", "", *block(detail.get("final") or "无已记录最终输出")]
    attempts = [a for a in unit.get("attempts", []) if a["sample_id"] == row["sample_id"] and a["epoch"] == row["epoch"]]
    if len(attempts) > 1:
        lines += ["尝试历史（沿用现有日志选择结果，不重新择优）：", ""]
        lines += table(["尝试 ID", "状态", "评分", "本报告选中"], [(a.get("attempt_id", a.get("sample_uuid")), a["status"],
            (a.get("score") or {}).get("value", "无评分"), a.get("attempt_id") == row.get("attempt_id")) for a in attempts])
    lines += ["**Evidence**", "", f"样本定位：`sample_id={row['sample_id']}`，`epoch={row['epoch']}`，`uuid={row.get('sample_uuid', UNKNOWN)}`。", ""]
    if row.get("log"):
        lines.append("- " + link(root / row["log"], destination, "Inspect 完整日志：题目、模型与工具事件、错误和评分"))
    for path in verifier.get("paths", []):
        lines.append("- " + link(root / path, destination, "官方评分证据：" + Path(path).name))
    for artifact in row.get("artifacts", []):
        lines.append("- " + link(root / artifact["path"], destination, artifact["path"]) + "；SHA256：" + text(artifact.get("sha256")))
    lines += ["", "---", ""]
    return lines


def render_markdown(report, destination):
    """Return Markdown only; all input report structures remain unchanged."""
    destination = Path(destination)
    lines = ["# Agent 实验报告", "", "## 一、实验配置", "",
             f"报告数据整理时间：{timestamp(report.get('created_at'))}。时间统一使用 UTC（北京时间为 UTC+8）。", ""]
    for run in report["runs"]:
        lines += configuration(run, [t for t in report["tables"] if t["run_id"] == run["run_id"]], destination)
    lines += ["## 二、实验记录", ""]
    for run in report["runs"]:
        lines += server_timings(Path(run["path"]), destination)
    for unit in report["tables"]:
        run = next(r for r in report["runs"] if r["run_id"] == unit["run_id"])
        root = Path(run["path"])
        rows = unit["rows"]
        details = details_for(unit)
        dataset, issue = frozen_dataset(root, unit["benchmark"])
        lines += [f"### {cell(unit['benchmark'])} / {cell(unit['variant'])} / {cell(unit['run_id'])}", "", "**整体结果**", ""]
        scored = sum(r.get("score") is not None for r in rows)
        passed = sum(r.get("success") is True for r in rows)
        failed = sum(r.get("success") is False for r in rows)
        not_started = sum(r["status"] == "not_started" for r in rows)
        lines += table(["项目", "结果"], [("计划轮次", len(rows)), ("有效评分", scored), ("通过", passed),
            ("已评分未通过", failed), ("已评分但无二值判定", scored - passed - failed),
            ("已开始但无评分（含运行中未落盘）", len(rows) - scored - not_started), ("未开始", not_started),
            ("执行状态分布", unit.get("counts")), ("尝试与恢复", unit.get("attempt_counts")),
            ("有效评分覆盖", f"{scored}/{len(rows)}"), ("已确认通过 / 计划轮次", f"{passed}/{len(rows)}"),
            ("有效评分子集通过率", f"{passed}/{scored}" if scored else "不可计算"),
            ("本执行单元墙钟时间", fmt(unit.get("wall_seconds")) + " 秒")])
        lines += ["评分与执行终止方式分开统计：超时可能仍有官方评分；无评分不等于 0 分。运行未结束时，未落盘记录不能证明进程已中断。", ""]
        labels = {"primary": "官方主指标", "completion_rate": "正常完成率（不等于通过率）",
                  "throughput": "正常完成轮次吞吐", "tokens": "总 Token", "api_fees": "模型 API 费用",
                  "agent_seconds": "Agent 耗时（均值）", "total_seconds": "单题总耗时（均值）",
                  "setup_seconds": "准备耗时（均值）", "scoring_seconds": "评分耗时（均值）",
                  "human_intervention_rate": "人工介入题目比例", "intervention_requests": "介入请求次数",
                  "intervention_wait_seconds": "介入等待秒数", "intervention_refused": "被拒绝介入请求",
                  "intervention_timeouts": "介入等待超时"}
        labels.update({state + "_rate": label + "比例" for state, label in STATES.items()})
        lines += table(["指标", "值 / 已知量 / 覆盖 / 原因", "单位"], [(labels.get(k, k), metric_display(v), v.get("unit", "见指标定义")) for k, v in unit["metrics"].items()])
        if unit.get("official_metrics"):
            lines += ["**全部官方指标**", ""]
            lines += table(["评分器实例", "指标", "重复轮次汇总", "评分分量", "结果"], [(m["definition"].get("scorer_log_name", m["definition"]["scorer"]), m["definition"]["metric"],
                m["definition"].get("reducer", "mean"), m["definition"].get("input_key"), m["result"].get("raw_value", m["result"])) for m in unit["official_metrics"]])
        lines += ["以上统计沿用 JSON；不完整指标同时展示已有数量，不把缺失补成零。Token、费用包含日志中已记录的所有尝试；下方逐题数据仅对应选中尝试。", ""]
        lines += model_table(unit.get("calls", []), unit.get("attempts", rows))
        all_tools = [r for d in details.values() for r in d["tools"]]
        lines += ["**各 Tool 汇总（选中尝试）**", "", *tools_table(all_tools)]
        categories = defaultdict(list)
        for row in rows:
            if not (row.get("scoring_status") == "unscored" and row["status"] == "completed") and row["status"] != "not_started" and (row.get("success") is False or
                    row.get("score") is None or row["status"] in {"error", "timeout", "limit", "cancelled", "interrupted"}) and row.get("success") is not True:
                categories[details[(canonical(row["sample_id"]), row["epoch"])]["failure"][0]].append(row)
        if categories:
            lines += ["**失败分类汇总**", "", "分类用于汇总；具体发生阶段、异常、测试断言及证据缺口见各题记录。", ""]
            lines += table(["分类", "已评分未通过", "无评分", "题目 / 轮次"], [(k, sum(r.get("success") is False for r in group),
                sum(r.get("score") is None for r in group), ", ".join(f"{r['sample_id']} / {r['epoch']}" for r in group)) for k, group in categories.items()])
        systems = list(dict.fromkeys(s for d in details.values() for s in d["system"]))
        lines += ["**已记录系统提示词（去重）**", ""]
        for prompt in systems or ["原始日志未保存可提取的系统提示词；不使用当前代码默认值代替历史配置"]:
            lines += block(prompt)
        if issue:
            lines += [cell(issue), ""]
        for issue_item in unit.get("log_issues", []):
            lines += ["日志问题：" + cell(issue_item), ""]
        lines += ["**全部逐题记录**", ""]
        calls = {c["id"]: c for c in unit.get("calls", [])}
        for i, row in enumerate(rows, 1):
            lines += sample_section(row, details[(canonical(row["sample_id"]), row["epoch"])],
                dataset.get(canonical(row["sample_id"]), {}), [calls[k] for k in row.get("call_ids", []) if k in calls], run, unit, destination, i)
    if report.get("comparisons"):
        lines += ["### 对比结果", "", "仅展示已经执行的组间比较；并不表示已自动执行能力消融。", ""]
        lines += table(["Benchmark", "基线", "候选", "指标", "差值与覆盖", "条件差异"], [(c["benchmark"], c["baseline"], c["candidate"], name,
            delta, c["condition_differences"] or "已检查条件一致") for c in report["comparisons"] for name, delta in c["deltas"].items()])
    if report.get("pareto"):
        lines += ["**Pareto 分析**", "", *block(report["pareto"], "json")]
    lines += ["### Evidence 索引", "", "正文已展示配置、题目、指标与关键证据；完整机器数据保留在 [report.json](report.json)。", ""]
    for run in report["runs"]:
        root = Path(run["path"])
        paths = {"manifest.lock.json", "run.json"}
        for unit in report["tables"]:
            if unit["run_id"] == run["run_id"]:
                paths.add(f"datasets/{unit['benchmark']}.json")
                paths.update(r["log"] for r in unit["rows"] if r.get("log"))
                paths.update(a["path"] for r in unit["rows"] for a in r.get("artifacts", []))
        for path in sorted(paths):
            lines.append("- " + link(root / path, destination, f"{run['run_id']}/{path}"))
    return "\n".join(lines) + "\n"
