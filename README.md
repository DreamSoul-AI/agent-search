# Agent Benchmark Evaluation Framework

独立的 Agent 评测实验框架。以 Inspect AI 为唯一的样本执行引擎，通过薄适配器连接 Agent、Benchmark 和自定义 Metric，保存冻结配置、原始轨迹与可重建报告。

本目录不依赖 DreamArk 的运行入口，也不修改现有 Agent。首版采用 `per_sample`：每题、每个 epoch 都重新创建 Agent 和工作区，适合先比较普通 Agent 与 Lifelong Agent 在同一独立任务协议下的表现。

## 安装与运行

在本目录创建独立环境。已经为当前工作区建立了 `.venv`，不与仓库的产品环境混用。

```powershell
cd agent_benchmark
python -m venv .venv
.venv\Scripts\python.exe -m pip install -c constraints-windows-py313.txt -e ".[test,benchmarks]"
.venv\Scripts\python.exe -X utf8 -m agentexp validate configs/example_experiment.yaml
```

`constraints-windows-py313.txt` 记录验收使用的 Windows / Python 3.13 依赖组合。其他系统可先 `pip install -e ".[test]"`，重新完成接入测试后冻结该环境。`benchmarks` 是 GSM8K 所需的可选依赖；只使用自定义 JSONL 数据时不必安装。

示例清单使用 `http://127.0.0.1:8080/v1` 和 `local-model`。先将它们改为自己的 OpenAI 兼容 Chat Completions 端点与模型名；有认证时只填写 `api_key_env` 环境变量名。`validate` 不请求推理，但标准 Benchmark 准备阶段可能下载数据。

```powershell
.venv\Scripts\python.exe -X utf8 -m agentexp run configs/example_experiment.yaml
.venv\Scripts\python.exe -X utf8 -m agentexp resume eval_results/<run_id>
.venv\Scripts\python.exe -X utf8 -m agentexp report eval_results/<run_id>
.venv\Scripts\python.exe -X utf8 -m agentexp report eval_results/<run_a> eval_results/<run_b> --output comparison_reports/<new_name>
```

当前固定版本的 Inspect 在 Windows 非 UTF-8 默认编码下无法读取部分模型元数据，因此显式使用 `-X utf8`。也可以仅在评测终端设置 `$env:PYTHONUTF8="1"` 后使用 `.venv\Scripts\agentexp.exe`；不要为此修改产品代码或全局 Python 设置。

Python 调试入口与 CLI 共用同一实现，适配器中可以直接下断点：

```python
from agentexp.runner import run_experiment

if __name__ == "__main__":
    run_dir, exit_code = run_experiment("configs/example_experiment.yaml")
    print(run_dir, exit_code)
```

IDE 中同样给解释器添加 `-X utf8`。同一清单的执行、恢复和调度共用跨进程锁。

## 实验配置

完整字段见 [设计文档](../docs/Agent评测实验框架设计文档.md)，可运行结构见 [示例清单](configs/example_experiment.yaml)。未知字段、无效预算、重复 ID、不能对齐的受控变量会在准备阶段拒绝。

新增候选变体时，复制基线的模型、生成参数和工具配置，替换 `agent`、`agent_params`，再声明比较组：

```yaml
comparisons:
  - baseline: react
    variants: [react, lifelong]
    controlled: [model, generation, tools, benchmarks, execution, state_policy, intervention]
```

路径相对 YAML 文件解析，参数中 `path`、`file`、`*_path`、`*_file` 按路径处理。`limit` 选择基准固定顺序的前 N 题。数据、顺序、评分参数、插件源码指纹、依赖版本、有效生成参数和可获得的模型权重指纹进入冻结快照。初态目录复制到本次运行的 `initial_state/`，每轮再从这份副本创建工作区。

模型缓存关闭；`max_retries`、`timeout`、`max_connections` 由 execution 设置，不能在 generation 中重复覆盖。Token 上限按调用结算后的实际用量检查，当前调用可能越过阈值；经 `context.model` 的下一次生成会在轮次预算耗尽时被阻止。请求重试不增加独立重复次数。

## 接入 Agent

入口是可导入的 `module:create_agent`，无需继承框架基类。实现示例见 [ReAct](src/agentexp/solvers/react.py)。

```python
from agentexp.solvers import AgentResult

class MyAdapter:
    evidence_capabilities = {
        "model_calls": "complete", "tool_events": "complete", "intervention": "complete"
    }

    def __init__(self, params):
        self.params = params  # 构造时不建立资源

    async def run(self, context):
        # 仅在确认本轮所有调用都经过观测路径时，声明运行证据完整。
        for category in self.evidence_capabilities:
            context.mark_evidence(category, "complete", "All calls use the injected context")
        output = await context.model.generate(context.messages)
        return AgentResult([*context.messages, output.message], output)

    async def aclose(self):
        pass  # 幂等关闭会话、连接和自身子进程；异常、取消路径也会调用

def create_agent(*, params):
    return MyAdapter(params)
```

`context` 提供输入消息副本、模型、工具、`sample_id`、`epoch`、独立 `workspace`；不提供参考答案、Scorer 或 TaskState。工具调用用 Inspect 的 `execute_tools()` 或已验证的 Bridge，以保留调用与结果。最终消息须与 `ModelOutput` 一致。

`evidence_capabilities` 是接入能力声明；本轮完整性另用 `mark_evidence(category, status, reason)` 确认。没有确认的指标保留缺口，比较组要求的证据不完整时停止后续单元。黑盒 Agent 必须如实声明不可观测项；仅有最终答案不能声称完整轨迹。适配器不得私自更换受控模型、参数、工具或携带跨样本可变状态。

补充事件用 `context.emit_event(kind, payload, call_id=...)`，写入同一个 Inspect transcript。产物先写到工作区，再调用 `context.artifact(path)` 导出引用；工作区会在评分之后清理。文本产物和原生日志中的已知凭据会脱敏；截图、其他二进制产物以及外部程序自身日志的脱敏由适配器负责。

同进程取消要求 Agent 配合异步取消。包装器给 `aclose()` 10 秒清理时间；阻塞事件循环或吞掉取消信号的实现需要可终止的进程 / 沙箱适配器。Python 上下文隔离不是不可信代码的安全沙箱；有文件修改或代码执行能力的 Benchmark 应声明 Inspect sandbox，不能把仓库根目录作为 Agent 的可写环境。外部进程与沙箱适配还须验证崩溃后资源恢复，不能仅凭工厂可导入就投入长期运行。

## 接入 Benchmark

工厂必须由 Inspect `@task` 注册，签名为：

```python
def benchmark(params, agent, agent_params, tools, frozen_data, runtime) -> Task:
    ...
```

工厂保留原任务的准备、提示词、环境和评分协议，然后调用 `agentexp.benchmarks.bind_task(...)` 装配统一 Solver。协议必需工具通过 `required_tools` 传入；不能与变体工具重名。`success_values` / `failure_values` 明确二值成功语义，其他分数不会擅自阈值化。指定的 Scorer 和 scalar Metric 必须由 Task 声明，指标构造参数随快照保存。首版支持 `mean/max/median/mode` epoch reducer；多分量评分应先在基准适配器中明确要报告的标量口径。

主指标的单位与优化方向通过 `bind_task(metric_semantics={"accuracy": {"unit": "ratio", "direction": "maximize"}})` 声明。未声明时仅展示成绩，不猜测损失、误差等指标的优化方向，也不将其纳入差异或 Pareto 计算。比例指标的绝对差异使用百分点。

`frozen_data` 非空时必须用其数据及协议重建任务，不能重新选择题目。框架提供 `use_frozen_dataset()`；复杂任务还应保存可重建的准备参数。工厂入口及参数进入原生日志，支持新进程中的 `eval_retry()`。

内置接入：

| 工厂 | 数据与协议 |
|---|---|
| `agentexp.benchmarks:json_task` | 自定义 JSON / JSONL，`params.path`、可选 `version`；`exact` + `mean` |
| `agentexp.benchmarks:gsm8k` | `inspect-evals==0.21.0` 官方 GSM8K，`fewshot/fewshot_seed/shuffle_fewshot`；保留官方提示词及 `match(numeric=True)`，选择 `match` + `accuracy` |

GSM8K 首次准备可能下载官方固定 revision 的数据；执行与恢复使用冻结数据及提示词，不再次下载。官方 Solver 结构发生变化时适配器会拒绝运行，需重新验证。接入协议测试使用小型内存数据，未生成官方全量成绩。

## 自定义指标与人工介入

配置 `metrics.custom` 中的 `name`、`function`、`params` 和 `required_evidence`。函数只能读取已有证据：

```python
def metric(*, evidence, params):
    rows = evidence["results"]
    return {"value": len(rows), "unit": "rounds", "direction": "none",
            "sample_count": len(rows)}
```

证据包含冻结清单、逻辑结果、实际尝试、模型调用和产物引用，为只读嵌套结构。指标返回单位、方向和样本数 / 分母；不可用时返回 `value=None` 和 `reason`。缺证据或实现指纹变化时不执行该指标。需要模型裁判的逻辑放在 Scorer，不能藏在离线 Metric 中。

`intervention.policy: forbid` 会记录请求并立即返回不可用。`callback` 需要异步函数与超时，函数返回 `{"response": ..., "source": "human" | "automation" | "unknown"}`。只有明确收到真人响应才计入人工介入；报告分开列出自主、人工辅助和来源未知的覆盖与成绩。

## 结果与统计口径

每次新实验产生独立目录；`report` 每次生成新版本，不触发 Agent 或推理请求。

```text
eval_results/<run_id>/
  manifest.lock.json          # 配置、代码/依赖指纹与数据清单
  run.json                    # 单元状态、进程身份、恢复次数和退出码
  data/                       # 冻结样本与需要恢复的协议
  initial_state/              # 可选初态副本
  logs/<variant>/<benchmark>/ # Inspect 原生 .eval
  services/                   # 托管模型日志、属性、启动耗时及进程身份
  artifacts/                  # 导出产物
  reports/<report_id>/        # report.md 与 report.json
```

报告按基准和数据指纹分表，保留每题每轮成绩、互斥终止状态、覆盖率、完整 / 子集指标、单位、方向和证据链接。Pass@k 表示至少一次成功，Pass^k 表示 k 次全部成功；恢复改变独立性时不混入这两个指标。部分成绩的差异在共同可计算题目上重新计算，并标为描述性子集结果；不能对齐的其他指标显示 N/A。

Token 和模型 API 费用按实际调用 ID 去重，并区分 Agent / Evaluator。原始 usage 保存在调用证据中。请求重试或进程强制终止导致用量丢失时，总量为 Unknown，另列已知部分。收费端点没有费率时费用为 N/A；托管本地模型 API 费用为 0，不代表电力、硬件或工具服务免费。

费率 JSON 示例（每百万 Token；键为报告中的完整模型名）：

```json
{"currency":"USD","version":"your-price-snapshot","models":{
  "openai-api/agentexp/your-model":{"input":1.0,"output":2.0,"cache_read":0.1,"cache_write":1.25}
}}
```

通过 `cost.billing_file` 引用。费用分账使用 native model event 位置区分 Agent 执行阶段与准备 / 评分阶段；异步外部调用需在适配器结束前收齐，否则不能声明完整观测。

单题耗时、Agent 执行、准备和评分计时分别记录，未观测分项不补零。单元 throughput 分母为其执行墙钟时间；模型加载另存服务记录，整次首次运行墙钟包含加载和清理。强制中断的墙钟缺口、恢复等待不推算为实测耗时。

可选 `report ... --pareto primary tokens` 返回条件一致、所选指标完整且可优化的配置前沿。排除项保留在报告中；首版不做显著性检验或自动淘汰配置。

## 托管本地模型

设置 `AGENTEXP_LLAMA_SERVER` 为 `llama-server.exe` 路径，model 类型使用 `llama_cpp` 并提供 GGUF 路径。启动时验证端口、健康状态、模型别名和实际上下文大小，保存权重 / 服务文件指纹、属性和加载时间。模型服务只绑定 loopback。

首版每个变体重启进程，并禁用 warmup、请求 prompt cache，以明确记录冷启动条件；同一变体的多个基准共用该服务。服务使用单 slot，清单并发仍控制 Inspect 在途样本和请求，不能把它解读为 GPU 并行度。框架只结束自己创建且 PID / 创建时间匹配的进程，已有端点不会被关闭。

生命周期测试使用可控服务替身；真实 GGUF、GPU 卸载和特定 llama.cpp 构建仍需在部署机器小样本验收。

## 无人值守与恢复

操作系统调度调用 [scheduled_run.py](scripts/scheduled_run.py)，不需要常驻框架服务：

```powershell
.venv\Scripts\python.exe -X utf8 scripts/scheduled_run.py configs/example_experiment.yaml --output-root eval_results --max-resumes 3
```

部署时使用绝对路径、固定输出根目录。每次触发先检查锁和旧运行：未结束且旧进程已退出时恢复原快照；没有未结束运行才新建实验。已结束错误单元不会自动重跑；取消、清理异常、恢复不兼容或恢复次数达到上限会停止自动执行，处理后显式 `resume` 或 `run`。

[Windows 调度模板](scripts/schedule.example.xml) 使用每小时触发、忽略重入、最多三次操作系统异常重启。替换其中四个路径占位符后手动导入任务计划程序；本项目不会自动注册系统任务。不同清单如果共享同一个托管模型端口 / GPU，应在任务计划中串行安排。

| 退出码 | 含义 |
|---|---|
| 0 | 执行及报告成功；低分不属于执行错误 |
| 1 | 运行结束，含执行错误、未执行单元或报告失败 |
| 2 | 配置、依赖、恢复或清理问题，停止自动执行 |
| 3 | 锁被占用，本次跳过 |
| 130 | 用户取消，停止自动执行 |

恢复复用已完成样本，保留历史错误、重复尝试和用量。它恢复到样本边界，不恢复任意 Agent 的内部执行位置。依赖 / 实现指纹变化、日志损坏、资源状态无法确认时明确失败，不静默另建实验。

## 验证

```powershell
.venv\Scripts\python.exe -X utf8 -m pytest tests -q
.venv\Scripts\python.exe -m pip check
```

测试范围和当前验证边界见 [VALIDATION.md](VALIDATION.md)。首次接入实际 Agent、标准任务或模型服务后，都需要验证输入输出、工具、官方评分、证据完整性、状态隔离以及异常 / 取消 / 崩溃恢复，再扩大实验规模。
