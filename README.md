# Agent Benchmark Evaluation Framework

独立的 Agent 评测实验包。通过配置选择 Agent、Benchmark 和 Metric，直接运行 Inspect AI / Inspect Harbor / EvalScope 已有的评测定义；本框架管理实验冻结、运行记录、对比和标准报告。自定义 Benchmark 也可以通过插件接入。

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

### 运行现成 Benchmark

现成 Benchmark 通过上游原生入口加载，不需要在本框架逐个注册，也不需要先转成我们的 JSONL。数据下载、环境准备、任务执行和评分沿用所选 Benchmark 的实现；数据授权、Docker、模型服务等前置条件仍需满足。

选择需要的底座安装到独立环境，保持依赖隔离。在本目录执行：

```powershell
# Inspect Evals 与 Inspect Harbor：使用 Python 3.12 或以上
python -m venv .venv-inspect
.venv-inspect\Scripts\python -m pip install -r requirements-inspect.txt

# EvalScope：此 Windows 安装组合使用 Python 3.12
py -3.12 -m venv .venv-evalscope-py312
.venv-evalscope-py312\Scripts\python -m pip install -r requirements-evalscope.txt
```

依赖文件记录了实际验证过的版本组合。Inspect Harbor 所需的 OpenAI SDK 与核心环境版本不同，因此通过 `benchmark.python` 选择独立解释器，不混装或跳过依赖检查。Linux/macOS 将示例中的解释器改成对应的 `bin/python`。

```powershell
.venv\Scripts\agentexp catalog inspect inspect_evals --python .venv-inspect\Scripts\python.exe
.venv\Scripts\agentexp catalog inspect inspect_harbor --python .venv-inspect\Scripts\python.exe
.venv\Scripts\agentexp catalog evalscope --python .venv-evalscope-py312\Scripts\python.exe
.venv\Scripts\agentexp validate examples/inspect-gsm8k.yaml
.venv\Scripts\agentexp run examples/inspect-gsm8k.yaml
```

`catalog` 展示已安装上游库提供的定义，不是允许名单。安装其他上游任务包或使用本地任务文件后，同样可以通过配置运行。

| 配置 | 用途 |
|---|---|
| [`inspect-gsm8k.yaml`](examples/inspect-gsm8k.yaml) | `inspect_evals/gsm8k`，上游自动加载数据；mock 模型、小样本、零样本提示，验证通路。 |
| [`evalscope-gsm8k.yaml`](examples/evalscope-gsm8k.yaml) | EvalScope 原生 `gsm8k`，使用其数据加载和评分；mock 模型。 |
| [`inspect-deepswe.yaml`](examples/inspect-deepswe.yaml) | `inspect_harbor/datacurve_deep_swe_1_1`，使用任务自带 Agent 和容器评测流程；运行前配置模型并启动 Docker。此配置不是 Lifelong 接入声明。 |

通用配置对应关系：

| 字段 | Inspect | EvalScope |
|---|---|---|
| `benchmark.backend` | `inspect` | `evalscope` |
| `benchmark.plugin` | 上游任务名或 `tasks.py@task_name` | 上游注册的 Benchmark 名 |
| `benchmark.parameters` | Task 工厂参数 | 该 Benchmark 的 `dataset_args` |
| `benchmark.options` | `eval_async` 原生选项，如 `limit`、`sample_id` | `TaskConfig` 原生选项，如 `limit`、`dataset_hub` |
| `benchmark.python` | 安装任务包及 Agent 的解释器 | 安装 EvalScope 及扩展的解释器 |
| `agent.plugin: native` | 保留 Task 原本的 Solver / Agent | 保留 Benchmark 原本的执行方式 |

配置中的任务文件、Solver 文件、解释器路径相对 YAML 文件解析。原生数据集的 split、revision 等须通过其原生参数设置；顶层 `benchmark.split` 是自定义插件的字段。Inspect 的 `benchmark.version` 不替代上游数据版本，应固定依赖并使用任务支持的版本参数。验证检查配置、依赖和能力边界，运行时由上游完成数据和环境准备；依赖缺失或上游不接受参数会明确失败。

参考上游：[Inspect Evals](https://inspect.aisi.org.uk/evals/)、[Inspect Harbor](https://github.com/meridianlabs-ai/inspect_harbor)、[EvalScope](https://evalscope.readthedocs.io/en/latest/get_started/basic_usage.html)。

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
    Plan --> Native[完整原生评测 / 每个 Variant 一个运行]
    Plan --> Custom[自定义 Benchmark / Trial 调度]
    Native --> Inspect[Inspect AI / Inspect Evals / Inspect Harbor]
    Native --> EvalScope[EvalScope]
    Custom --> Worker[独立 Attempt 工作进程]
    Agent[原生 Agent / 自定义 Agent] <--> Inspect
    Agent <--> EvalScope
    Agent <--> Worker
    Inspect --> Logs[上游评分 / 原始日志 / 报告]
    EvalScope --> Logs
    Worker --> Logs
    Logs --> Ledger[统一 Trial / Attempt / 证据账本]
    Ledger --> Metric[Metric 插件]
    Metric --> Report[不可变 JSON / Markdown 报告]
    Logs --> Report
```

- 原生评测保留完整 Task 流程、评分器、重复规则和官方汇总。每个 Variant 使用独立进程，底座负责题目并发；完成后把原始样本和事件映射到 Trial / Attempt。运行中查看原生日志，`status` 查看底座运行状态。官方汇总单独保存，多指标没有明确主分数时不强行合并成一个分数。
- 自定义插件路径中，每个 Attempt 使用独立进程和日志目录。实际模型请求、工具动作、人工事件持续写入 SQLite；汇总使用实际调用证据，不叠加底座汇总量。
- 任务答案不交给 Agent。Agent 只接收 `TaskInput`，Benchmark 保存参考资产并负责判分。插件是可信 Python 代码，进程隔离不构成恶意代码安全沙箱。
- 自定义插件默认每个 Trial 使用独立 Agent 状态和新环境。`inherit_per_sequence` 按任务 `sequence/position` 串行提交状态，Variant 和重复之间隔离；整个序列从指定初态重复。原生路径目前要求逐题隔离，不把上游逐题重复解释为 Lifelong 序列重复。
- 自定义路径中，Agent 完成后先保存输出再评分；评分失败可以恢复评分。原生路径使用上游评分过程，保存已完成的原生结果；恢复时可补导入和报告，已经开始的原生运行不会自动重跑。
- 自定义路径可配置 `max_infra_retries`，只重试 `InfrastructureError`，且要求 Benchmark 允许、安全初态可重建。原生路径不进行框架级重试。所有已记录的用量和日志保留。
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

### 在原生 Benchmark 中选择 Agent

Inspect 支持三种用法：保留任务自带 Agent（`native`）；指定原生 Solver（`inspect`）；使用上面的通用 Agent 插件（如 `my_agent`）。插件须安装到 `benchmark.python` 指向的环境。替换 Solver 保留 Task 的 setup、沙箱和评分器；原 Solver 内部声明的工具不会自动迁移，应在新 Solver 中声明，或为通用 Agent 显式配置：

```yaml
variants:
  - id: candidate
    agent: {plugin: my_agent, parameters: {}}
shared:
  model: {id: openai-api/local/local-model, base_url: "http://127.0.0.1:8000/v1"}
  tools:
    inspect:
      - plugin: inspect_ai.tool:bash
        parameters: {timeout: 300}
```

工具通过上游公共工厂创建，在 Task.setup 后加入；可用范围仍由 Benchmark 的沙箱和环境决定。自行声明了工具的原生 Solver 则使用：

```yaml
agent:
  plugin: inspect
  parameters:
    solver: my_solvers.py@my_solver
    args: {}
```

EvalScope 使用其原生 AgentStrategy / AgentRunner 接口；扩展模块在底座环境安装后由 `imports` 加载。例如原生 ReAct：

```yaml
agent:
  plugin: native
  parameters:
    agent_config: {mode: native, strategy: react, max_steps: 20}
```

自定义 Runner 改用 `agent_config: {mode: external, framework: <已注册 Runner>, environment: <已注册环境>}`，并在 `parameters.imports` 列出注册模块。外部 Runner 的模型调用未必经过底座，因此需要明确设置 `requirements: {controlled_variables: [], hard_limits: []}`，不能当作已证明模型一致的受控比较。部分 Benchmark 有自己的 Agent 执行循环；若上游无法应用指定的 Agent 替换，预检会拒绝，避免实际运行成另一个 Agent。

当前未新增 Lifelong 专属包装，也没有改动产品的下三层和 Lifelong ReAct。后续可用现有 Agent 对接上述接口，先核对实际模型、工具、评分和日志，再进行性能比较。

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
| `react` | 直接复用 Inspect 原生 `react(submit=False)`，通过 Context 连接模型和工具；无工具调用的最终回答结束任务。 |
| `jsonl` | 自定义文本题；字段 `id/input/target`，可选 `split/sequence/position`；去除首尾空白后按字符串精确评分。 |
| `gsm8k` | 本地固定版本 GSM8K JSONL；保留原项目 `####` 答案提取与字符串匹配口径，使用零样本提示。限定 `train/test`，不允许跨题状态继承。 |
| `counter` | 本地交互环境：`add` 动作修改计数器，评分检查终态而非 Agent 的文字声明。 |
| 内置 Metric | benchmark_score、token_usage、cost、runtime、human_intervention。 |

优先使用原生 GSM8K 示例自动加载数据。旧的 `gsm8k.yaml` 保留为本地固定数据文件用法，路径和提交号由使用者配置；不是所有 Benchmark 都必须手动准备文件。小样本结果只代表所选任务，不作为完整标准测试集成绩。

已有配置迁移：`react` 版本改为 `1.1`，模型须支持原生工具调用；删除多余的 `dreamark_react` 插件。旧实验仍可读取和导出已有证据，源码发生变化的未完成实验须另建，避免把不同实现混进同一实验。

## 预算、人工介入与调度

以下人工等待、框架基础设施重试和严格本地期限适用于自定义插件路径。原生路径默认 `hard_limits: []`、`human_intervention: forbid`；不具备通用人工检查点，也不能通过停止本地进程确认远程沙箱已停止。Inspect 的执行期限和逐题 Token 限制交给底座；EvalScope 的 `execution.timeout_seconds` 不代表整题墙钟超时，应配置上游 Runner / generation / Benchmark 支持的原生限制。未观测到的用量、耗时或人工介入显示为未知。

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
- 人工介入未被底座观测时，成绩单独列入“介入未知”组。EvalScope 原生缓存不单独保留原始题目输入；没有原始输入或冻结的本地数据摘要时，保留官方成绩和轨迹，但不把相同题号直接视为可配对的同一道题。远程数据应固定上游 revision，以便复现。
- 本地模型性能比较应在 `shared.resources` 记录硬件、推理后端、量化、预热、缓存及资源分配条件。框架记录并发和运行顺序，不负责 GPU 配额管理。
- `model.id/base_url/generation` 是当前的显式配置；不提供隐式模型别名注册表。未知配置字段直接报错。
- 事件和报告按字段过滤常见凭据并留下 `field-v1` 标记。私有账本中的执行配置、任务和状态按原值保存，避免脱敏改变恢复结果；自由文本、插件自写文件与底座原始日志也可能包含业务内容，不能直接当作可公开分享的数据。插件应在采集边界处理敏感内容，密钥使用供应方环境变量。
- 现成 Benchmark 的范围由已安装上游提供方决定，核心不维护名字白名单。上游尚无定义的 Benchmark 仍需按其官方协议提供 Task / adapter；Agent 也须能使用该任务的输入、工具和环境。框架不会把未经支持的任意组合伪装成运行成功。

## 开发验证

```powershell
.venv\Scripts\python -m pip install -e ".[test]" -e tests/fixture_plugin
.venv\Scripts\python -X utf8 -m pytest tests -q
```

`tests/fixture_plugin` 是独立安装的测试插件，覆盖跨进程发现、状态继承、基础设施故障、人工请求、自定义指标；不用于真实性能报告。原生底座测试使用真实库和本地 mock 模型；EvalScope 专属测试在其独立环境中安装测试依赖后运行。验收范围和结果见 [VALIDATION.md](VALIDATION.md)。
