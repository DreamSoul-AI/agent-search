# Agent Benchmark Evaluation Framework

独立的 Agent 评测实验包。通过 `Agent + Benchmark + Metric` 插件组合实验，使用 Inspect AI 执行模型调用、生成评测日志；本框架管理配置冻结、Trial / Attempt、状态序列、恢复、周期计划和报告。

不启动 DreamArk 主程序，不使用产品数据库，不修改现有 Python 或桌面应用依赖。默认数据写入当前目录的 `.agentexp/`，可以通过 `--root` 指定其他位置。

## 安装与运行

Python 3.11 及以上。在本目录执行：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[test,openai]"
.venv\Scripts\agentexp list agents
.venv\Scripts\agentexp validate examples/smoke.yaml
.venv\Scripts\agentexp run examples/smoke.yaml
```

Linux/macOS 使用 `.venv/bin/python` 和 `.venv/bin/agentexp`。Windows 下如果直接调用 Inspect 或运行测试，使用 `python -X utf8`；框架启动的工作进程已启用 UTF-8。

`smoke.yaml` 使用 Inspect 自带 mock provider，验证执行、评分、用量、日志与报告通路。它不会正确回答示例题目，得分为 0 是正常结果；这不是模型性能测试。

实际模型使用 `examples/comparison.yaml`：修改 `shared.model.id` 和 `base_url`。本地兼容服务使用 `openai-api/local/<模型 ID>`，凭据放在 `LOCAL_API_KEY`；无鉴权服务也需设置一个本地占位值。`api: chat_completions` 或 `responses` 明确指定接口，`auto` 使用底座默认选择。`openai/...` 用于 OpenAI 模型，具有相应模型的参数处理规则；其他服务参照 [Inspect Provider 文档](https://inspect.aisi.org.uk/providers.html)，按要求安装 SDK 和设置环境变量。不会自动加载仓库根目录 `.env`。先使用小任务集验证，再扩大规模。

```text
agentexp --root .agentexp status <experiment-id>
agentexp --root .agentexp cancel <experiment-id>
agentexp --root .agentexp resume <experiment-id>
agentexp --root .agentexp report <experiment-id>
agentexp --root .agentexp compare <experiment-a> <experiment-b>
```

`run` 在前台调度；`cancel` 写入持久化请求，由正在运行的调度器停止工作进程。调度器不在线时，`resume` 会处理该请求。`plan` 只冻结实验、不执行，可用于先检查完整规格。一个实验只允许一个调度器持有锁。

Python API 与 CLI 使用同一套实现：

```python
from agentexp.api import Framework

framework = Framework(".agentexp")
validation = framework.validate("examples/smoke.yaml")
experiment = framework.run("examples/smoke.yaml")
snapshot = framework.report(experiment["id"])
print(snapshot["paths"]["markdown"])
```

## 实验、执行和证据

```mermaid
flowchart LR
    Config[实验配置] --> Plan[校验与冻结]
    Plan --> Runner[Trial / Attempt 调度]
    Runner --> Worker[独立工作进程 / Inspect]
    Agent[Agent 插件] <--> Worker
    Benchmark[Benchmark / Environment] <--> Worker
    Worker --> Ledger[SQLite 事件与状态]
    Worker --> Logs[Inspect .eval 日志]
    Ledger --> Metric[Metric 插件]
    Metric --> Report[不可变 JSON / Markdown 报告]
    Logs --> Report
```

- 每个 Attempt 使用独立进程和日志目录，避免 Inspect 的单进程并发约束。实际模型请求、工具动作、人工事件持续写入 SQLite；汇总只使用这一个用量来源，不再叠加 Inspect 汇总量。
- 任务答案不交给 Agent。Agent 只接收 `TaskInput`，Benchmark 保存参考资产并负责判分。插件是可信 Python 代码，进程隔离不构成恶意代码安全沙箱。
- 默认每个 Trial 使用独立 Agent 状态和新环境。`inherit_per_sequence` 按任务 `sequence/position` 串行提交状态，Variant 和重复之间隔离；整个序列从指定初态重复。失败后的同序列后继停止推进。
- Agent 执行完成后先持久化输出、环境终态和输出状态，再评分。评分失败可以 `resume`，不会重跑已确认的 Agent。评分结果与环境清理结果分别记录。
- 基础设施重试默认关闭。打开 `max_infra_retries` 时，只重试 `InfrastructureError`，且要求 Benchmark 允许、安全初态可重建。答错和 Agent 逻辑错误不重试。所有 Attempt、用量和日志保留。
- 调度器重启先核对 PID 和创建时间，避免重复派发仍运行的工作。执行结果或外部副作用不明确时标记 `unknown`，不会自动重放，也不会推进依赖状态。需要人工核实原始证据；另建实验不等于确认旧执行已停止。
- 报告冻结配置、任务、实现版本及源码摘要、事件、指标算法、日志标识和文件摘要。每次生成新报告，历史文件不覆盖。缺失指标标为 `unavailable`，部分计量标为 `partial`。

## 接入 Agent、Benchmark、Metric

公共契约在 [`contracts.py`](src/agentexp/contracts.py)，现成实现见 [`builtins.py`](src/agentexp/builtins.py)。插件通过 Python entry points 注册，新增插件无需修改执行器：

```toml
[project.entry-points."agentexp.agents"]
my_agent = "my_package:MyAgent"

[project.entry-points."agentexp.benchmarks"]
my_benchmark = "my_package:MyBenchmark"

[project.entry-points."agentexp.metrics"]
my_metric = "my_package:MyMetric"
```

工厂接收 YAML `parameters`；未知插件、版本不符、能力不足在预检时报错。能力声明须与实际实现一致，特别是外部调用、工具控制、用量覆盖和状态恢复。

Agent 实现 `async run(context) -> AgentResult`。调用 `context.generate/complete` 使用受控模型；调用 `context.act` 使用允许的环境动作。`context.budget/cancelled()` 提供预算及取消请求，Agent 可见环境只开放观察和动作，不开放评分用私有快照。外部 Agent 可以封装自己的调用，但不能声明框架实际无法确认的变量和观测能力。CLI、HTTP、容器等传输由相应插件实现，核心不预设其生命周期。

Benchmark 提供 Task 列表、环境工厂和评分器，可按自身协议提供 `aggregate`。环境实现初始化后的观察、动作、终态和清理；如需在人工等待后保留已发生的操作，须额外提供 `restore(snapshot)`。Agent 的状态检查点不能代替环境检查点。

评分器可选声明 `score(..., *, context)`，通过裁判上下文调用同一受控模型；实际提示、参数、调用与用量按 `judge` 独立归属，不混进 Agent 开销。裁判不能通过该上下文修改环境、Agent 状态或发起人工请求。

Metric 声明版本、所需证据、单位、方向、层级、缺失规则与聚合方法，`compute(evidence)` 返回带 `value/status` 的 JSON。安装新指标后执行：

```text
agentexp report <experiment-id> --metric my_metric
```

它只重算已有证据，并保留原实验指标。新的指标定义和源码摘要进入新报告；证据不足不会重跑 Agent 补数据。输出可以是结构化数据；内置标量聚合支持 sum/mean/min/max，其他聚合由指标结果表达。

## 内置组件

| 组件 | 实现与边界 |
|---|---|
| `direct` | 单次受控模型调用。 |
| `react` | 文本 JSON 动作协议的 ReAct 循环，模型调用和环境动作可追踪。 |
| `dreamark_react` | 可选接入现有 DreamArk 公共 ReAct 程序，保留原生工具调用，模型和工具由框架注入。工具参数放在 `arguments` 对象中。 |
| `jsonl` | 自定义文本题；字段 `id/input/target`，可选 `split/sequence/position`；去除首尾空白后按字符串精确评分。 |
| `gsm8k` | 本地固定版本 GSM8K JSONL；保留原项目 `####` 答案提取与字符串匹配口径，使用零样本提示。限定 `train/test`，不允许跨题状态继承。 |
| `counter` | 本地交互环境：`add` 动作修改计数器，评分检查终态而非 Agent 的文字声明。 |
| 内置 Metric | benchmark_score、token_usage、cost、runtime、human_intervention。 |

使用 DreamArk 插件时，**只在评测虚拟环境**安装其核心依赖：

```powershell
.venv\Scripts\python -m pip install -e ../python
```

不安装 DreamArk backend 重型模型依赖，也不启动应用。当前没有 Lifelong 专属适配器；接入它需要实现同一套通用协议并证明状态、工具和用量的可控范围。

GSM8K 数据来自 [原始项目](https://github.com/openai/grade-school-math)，评分口径见 [dataset.py](https://github.com/openai/grade-school-math/blob/master/grade_school_math/dataset.py)。从固定提交获取 `grade_school_math/data/test.jsonl`，放到 `examples/data/gsm8k-test.jsonl`，将提交号填入 `gsm8k.yaml`。实验会另外冻结所选任务内容摘要。限制样本量的结果会按所选任务数报告，不能冒充完整标准测试集成绩。

## 预算、人工介入与调度

`requirements.hard_limits: [timeout]` 表示受控本地工作进程的执行期限；可能发生外部副作用而无法确认停止的插件会被拒绝。中断时尚未返回的远程模型用量仍可能未知，报告保留这一状态。

Token 预算使用供应方调用后的计量：达到阈值后停止后续调用/派发，在途请求可能超额。这不满足严格的预留式预算，因此 `hard_limits` 包含 `budget` 时预检拒绝执行。没有可核验的输入计量和输出预留能力时，不承诺绝不会超额。

人工介入支持 `forbid`、`block_and_continue`、`record_and_continue`。Agent 必须通过 `context.ask_human` 请求；允许等待时先写可恢复检查点。等待释放执行槽，独立任务继续；请求、响应、等待时长分别记录。查阅事件后响应：

```text
agentexp respond <human-request-id> "response text"
```

正在运行的调度器会接续检查点；没有调度器时再执行 `resume`。等待到 `human_timeout_seconds` 到期后结束该 Trial。人工辅助结果及继承其状态的后续结果单独标记。

周期配置示例：

```yaml
schedule:
  interval_seconds: 86400
  overlap: skip
  pause_after_consecutive_infra_failures: 3
```

```text
agentexp schedule create experiment.yaml
agentexp schedule serve
agentexp schedule status <schedule-id>
agentexp schedule pause <schedule-id>
agentexp schedule resume <schedule-id>
```

`serve` 是持久化调度器，需由操作系统服务或进程管理器保持运行；创建计划不自动安装系统服务。每次触发独立实验，支持 skip/queue；连续整场基础设施失败暂停，待核实执行暂停计划。暂停计划不取消当前实验。

## 指标与使用限制

- 内置 Cost 是配置费率估算的模型费用，按 Agent/state/judge 归属分开；不假装拥有供应方账单、工具费、环境资源费或历史记忆构建成本。费率键为 `input_per_million/output_per_million/cache_read_per_million/cache_write_per_million`，另填 `price_version/currency`。整场费用不完整时明确报告，不生成虚假的 Pareto 排名。
- 独立任务对比先按 Task 合并重复；状态继承按完整序列重复作为统计单位。提供配对差异和条件允许时的 bootstrap 区间，同时保留失败分布和有效覆盖率，不自动宣称稳定收益。
- 本地模型性能比较应在 `shared.resources` 记录硬件、推理后端、量化、预热、缓存及资源分配条件。框架记录并发和运行顺序，不负责 GPU 配额管理。
- `model.id/base_url/generation` 是当前的显式配置；不提供隐式模型别名注册表。未知配置字段直接报错。
- 事件和报告按字段过滤常见凭据并留下 `field-v1` 标记。私有账本中的执行配置、任务和状态按原值保存，避免脱敏改变恢复结果；自由文本、插件自写文件与底座原始日志也可能包含业务内容，不能直接当作可公开分享的数据。插件应在采集边界处理敏感内容，密钥使用供应方环境变量。
- 所有适配器都须声明可控和可观测边界。支持通用协议不等于已经适配所有 Agent、容器和网站基准；外部环境的初始化、官方评分与恢复仍由对应插件负责。

## 开发验证

```powershell
.venv\Scripts\python -m pip install -e ".[test]" -e tests/fixture_plugin
.venv\Scripts\python -X utf8 -m pytest tests -q
```

`tests/fixture_plugin` 是独立安装的测试插件，覆盖跨进程发现、状态继承、基础设施故障、人工请求、自定义指标；不用于真实性能报告。DreamArk 桥接测试需要前述可选依赖。测试使用 Inspect 的实际 Python 引擎和 `.eval` 日志，但 mock 模型与测试数据不构成真实模型的基准成绩。
