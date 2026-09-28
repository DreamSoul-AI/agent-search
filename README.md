# Agent Benchmark Evaluation Framework

独立的 Agent 评测实验框架。以 Inspect AI 为唯一的样本执行引擎，通过薄适配器连接 Agent、Benchmark 和自定义 Metric，保存冻结配置、原始轨迹与可重建报告。

框架不依赖 DreamArk 的运行入口；可选的 Lifelong 适配器复用应用内核，通过工具注册注入接到评测环境。采用 `per_sample`：每题、每个 epoch 都重新创建 Agent 和工作区，先评估同一独立任务协议下的表现，不把它解释为跨任务持续学习收益。

## 安装与运行

在本目录创建独立环境。已经为当前工作区建立了 `.venv`，不与仓库的产品环境混用。

```powershell
cd agent_benchmark
python -m venv .venv
.venv\Scripts\python.exe -m pip install -c constraints-windows-py313.txt -e ".[test,benchmarks,lifelong]"
.venv\Scripts\python.exe -X utf8 -m agentexp validate configs/experiments/arithmetic_pilot.yaml
```

`constraints-windows-py313.txt` 记录验收使用的 Windows / Python 3.13 依赖组合。其他系统可先 `pip install -e ".[test]"`，重新完成接入测试后冻结该环境。`benchmarks` 是 GSM8K 所需的可选依赖；只使用自定义 JSONL 数据时不必安装。

默认示例使用共享注册配置中的 Lifelong 和本地 Qwen 模型。先核对 `configs/models.yaml` 的模型根目录与 llama-server 路径，再在实验矩阵选择已具备运行条件的模型。使用已有端点时，在模型注册文件的 `profiles` 定义端点；有认证时只填写 `api_key_env` 环境变量名。`validate` 不请求推理，但标准 Benchmark 准备阶段可能下载数据。

```powershell
.venv\Scripts\python.exe -X utf8 -m agentexp run configs/experiments/arithmetic_pilot.yaml
.venv\Scripts\python.exe -X utf8 -m agentexp resume eval_results/<run_id>
.venv\Scripts\python.exe -X utf8 -m agentexp report eval_results/<run_id>
.venv\Scripts\python.exe -X utf8 -m agentexp report eval_results/<run_a> eval_results/<run_b> --output comparison_reports/<new_name>
```

当前固定版本的 Inspect 在 Windows 非 UTF-8 默认编码下无法读取部分模型元数据，因此显式使用 `-X utf8`。也可以仅在评测终端设置 `$env:PYTHONUTF8="1"` 后使用 `.venv\Scripts\agentexp.exe`；不要为此修改产品代码或全局 Python 设置。

`run` / `resume` 默认向终端显示运行目录、样本开始与结束、模型生成、DeepSWE 命令执行和官方评分阶段。等待中的异步操作每 10 秒显示已等待时间，命令结束显示退出码和是否超时；不将提示词或工具输出刷到终端。添加 `--quiet` 可关闭这些进度行，完整轨迹仍写入原有日志。Python API 默认不显示进度，需要时可用 `agentexp.progress.progress_output()` 包住调用。

Python 调试入口与 CLI 共用同一实现，适配器中可以直接下断点：

```python
from agentexp.runner import run_experiment

if __name__ == "__main__":
    run_dir, exit_code = run_experiment("configs/experiments/arithmetic_pilot.yaml")
    print(run_dir, exit_code)
```

IDE 中同样给解释器添加 `-X utf8`。同一清单的执行、恢复和调度共用跨进程锁。

## 实验配置

完整字段见 [设计文档](../docs/agent_info/benchmark_eval_framework/Agent评测实验框架设计文档.md)，可运行结构见 [示例清单](configs/experiments/arithmetic_pilot.yaml)。未知字段、无效预算、重复 ID、不能对齐的受控变量会在准备阶段拒绝。

已有内联 `variants` / `benchmarks` 清单继续可用，[兼容示例](configs/compat/example_experiment.yaml)仅演示旧格式，不作为日常入口。比较条件可手动声明：

```yaml
comparisons:
  - baseline: react
    variants: [react, lifelong]
    controlled: [model, generation, tools, benchmarks, execution, state_policy, intervention]
```

路径相对 YAML 文件解析，参数中 `path`、`file`、`*_path`、`*_file` 按路径处理。`limit` 选择基准固定顺序的前 N 题。数据、顺序、评分参数、插件源码指纹、依赖版本、有效生成参数和可获得的模型权重指纹进入冻结快照。初态目录复制到本次运行的 `initial_state/`，每轮再从这份副本创建工作区。

Inspect 响应缓存关闭；llama.cpp 提示词缓存由 `model.cache_prompt` 控制。`max_retries`、`timeout`、`max_connections` 不能在 generation 中重复覆盖；请求超时优先使用模型连接配置，否则使用 execution 设置。Token 上限按调用结算后的实际用量检查，当前调用可能越过阈值；经 `context.model` 的下一次生成会在轮次预算耗尽时被阻止。请求重试不增加独立重复次数。

### 共享配置与实验矩阵

无需为每个 Agent × Benchmark 编写文件。共享定义位于 `configs/models.yaml`、`agents.yaml`、`benchmarks.yaml`；实验计划放在 `configs/experiments/`。模型注册文件引用下三层的完整 LLM/VLM 目录和机器上的 llama-server 路径，不复制一份 YAML 给每个模型。`profiles` 仅用于需要命名的特殊模型/生成配置；同名 profile 优先于目录模型 ID。

```yaml
registry:
  models: ../models.yaml
  agents: ../agents.yaml
  benchmarks: ../benchmarks.yaml
matrix:
  agents: [react, lifelong]
  models: [Qwen3.8-27B-UD-IQ3_S]
  benchmarks: [arithmetic, gsm8k]
generation:
  max_tokens: 2048
benchmark_overrides:
  gsm8k:
    limit: 3
```

这是选择部分，需同时填写 `name` 和需要的 `output`；`execution` 可省略。完整示例见 [算术小样本](configs/experiments/arithmetic_pilot.yaml) 和 [编码小样本](configs/experiments/coding_pilot.yaml)。矩阵按模型、Agent 的声明顺序生成 `agent--model` 变体，再执行所有选定 Benchmark。选择重复 ID、缺失入口或不支持的组合会报错，不静默跳过。

`generation` 覆盖模型 profile 的默认生成参数，`benchmark_overrides` 只允许覆盖所选基准的 `params` 和 `limit`。路径相对于定义它的配置文件解析。解析结果继续使用原来的 Manifest 校验与冻结机制；恢复不重新读取共享 YAML。

当所有受控条件一致时，可设置 `compare_agents: <基线Agent ID>`，自动为每个模型生成比较组。内置简化 ReAct 与 Lifelong 的认知工具集不同，不能直接声明工具相同；如要比较不同工具策略，需显式设置 `comparisons.controlled` 并说明差异，或先提供同工具集的基线适配器。

### 执行安排与预算

`execution` 可以省略，默认并发 1、每题重复 1 次、请求重试 2 次、请求超时 120 秒。模型 profile / 目录中的请求超时仍优先于实验默认值。

`timeout_seconds_per_task`、`max_turns_per_task`、`budget.max_tokens_per_task` 均可单独设置。省略或填 `null` 表示不增加该项实验上限；`0`、负数和字符串无效。`budget` 容器可省略或写 `{}`，不使用 `budget: null`。例如只加样本执行时限：

```yaml
execution:
  timeout_seconds_per_task: 3600
```

Benchmark 自身声明的限制继续生效；同一维度同时存在实验与 Benchmark 上限时取更严格者，不用实验的大数覆盖官方小数。Inspect Task 的原限制、实验限制及有效值写入冻结协议和报告 JSON；DeepSWE 的每题 Agent / verifier 时限来自冻结任务文件，另保存在样本元数据中。省略 `execution` 不等于所有外部服务或任务环境无限运行。当前不引入额外预算配置层。

生成次数包括独立思考和压缩调用。总 Token 包括输入、输出和缓存读取，`generation.max_tokens` 则是单次输出上限，两者不要混淆。样本执行时限覆盖 Inspect 的任务设置和 Agent 执行，评分还有独立限制，因此不是整次命令（模型加载、镜像准备、评分、清理）的总墙钟时限。正式比较应事先选择并固定预算，再查看成绩，避免针对已知题目调参。

### Lifelong 与 DeepSWE v1.1

在本目录执行安装，使用两个独立 Python 环境。Pier 的依赖与当前 Inspect 环境不兼容，不要把它们装进同一个环境：

```powershell
.venv\Scripts\python.exe -m pip install -e ".[lifelong]"
.venv\Scripts\python.exe -m venv .pier-venv
.pier-venv\Scripts\python.exe -m pip install -c constraints-deepswe-windows-py313.txt -r requirements-deepswe.txt
git clone -c core.autocrlf=false https://github.com/datacurve-ai/deep-swe.git datasets/deep-swe
git -C datasets/deep-swe checkout 0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea
docker info
.venv\Scripts\python.exe -X utf8 -m agentexp validate configs/experiments/coding_pilot.yaml
.venv\Scripts\python.exe -X utf8 -m agentexp run configs/experiments/coding_pilot.yaml
```

已有数据目录无需再次 clone。先按机器实际位置修改 `models.yaml` 的模型根目录和 llama-server 路径；`benchmarks.yaml` 的 `pier_python_path` 指向独立 Pier 环境。需要 Linux Docker 服务；官方镜像首次下载、构建和验收会占用磁盘、内存与时间。上面的命令使用本地模型，不要求云端服务凭据。

编码样例选择一道 `abs-module-cache-flags`，实际预算以实验文件的 `execution` 为准，不代表正式对照实验必须采用的统一预算。思考、压缩也计入生成与 Token 预算。首次可先运行 `arithmetic_pilot.yaml` 验证 Lifelong 的模型与结束行为，再运行编码任务。增加任务时修改实验的 `benchmark_overrides.deepswe.params.task_ids`；省略 `task_ids` 则选取该版本全部任务，`limit` 取固定排序的前 N 个。

Lifelong 适配器使用真实 `LifelongRuntime` / `ReactSession`，保留 think、intentions、inspect_channel、speak_to_user、schedule_timer；任务命令通过 Benchmark 提供的 `bash` 在隔离环境内执行，并作为真实环境操作更新内核认知状态。环境描述使用容器实际目录和 Linux/Bash 信息，避免继承产品的 Windows 命令提示。当前编码配置不暴露产品本机 exec_command、session_io、apply_patch、媒体生成或第三方 Agent。`finish_task` 是显式提交入口，须单独调用；编码改动须先在任务仓库提交，官方 collect hook 才会提取补丁。`speak_to_user` 仅记录发言，人工帮助统一走 `request_human`，默认禁止介入并记录请求。

模型调用、usage、工具、思考/压缩事件由 Inspect 保存；每题状态数据库另存到 `artifacts/`。本地模型上下文窗口取实际配置的 `context_size`；云端或已有端点需在模型 profile 的 `model.context_window` 明确填写该端点的窗口限制，供真实内核管理上下文。窗口未知时拒绝运行，不假定所有云端模型相同。当前 Lifelong 接入只支持文本任务，宿主仍遵循产品内核的 Windows 平台限制；框架其他 Agent 的 VLM 输入能力不受影响。

DeepSWE 适配器通过 JSON 行协议连接官方 Pier，使用官方任务环境、collect hook 和独立 verifier。只将任务说明及允许的工具交给 Agent，不提供 tests/solution。Inspect 仍负责 Agent 执行、模型调用和预算；Pier worker 无模型调用。验证结果、CTRF、补丁和原始日志保存在 `artifacts/ab-*/`，官方二元 reward 为主分数，部分测试通过率保留为附加信息。验收环境失败或 reward 缺失记为错误，不伪装成 Agent 得分 0。官方 Agent 时限到达后，如果官方仍成功完成验证，保留该 reward，同时记录超时；不将 Agent 超时误判为验证基础设施失败。

`bash.timeout_seconds` 在容器内执行：到时先向命令进程组发送 TERM，最多等待 2 秒后 KILL，并确认停止。反馈保留已产生的 stdout/stderr、截断标记、退出码、`timed_out` 和实际耗时。普通超时、非零退出及工具参数错误作为 Inspect `ToolError` 交回 Agent，Lifelong 可继续诊断；不会自动重试命令或放宽预算。Docker/worker 失联、命令监督或进程回收失败仍是基础设施错误，停止样本并执行清理。传输另有“命令时限 + 15 秒”保护，避免 Docker 客户端一直等待。已主动脱离进程组的后台服务不属于该进程组回收范围，最终由 Pier 删除任务容器；正常退出且重定向输出的后台命令保持原 shell 行为。

命令监督脚本仅复制到容器 `/tmp`，要求任务镜像具有 Python 3 标准库及 Linux `/proc`，启动时检查；不安装额外依赖，不改官方任务或评分文件。

数据 Git revision、任务文件指纹、Lifelong 内核源码指纹、主环境与 Pier 环境依赖版本进入冻结记录。外部镜像标签及网络资源仍可能变化；配置冻结不保证远端资源永远可重建。评分运行失败或取消时，worker 负责回收本次环境；清理超时明确报错，需根据保存的 trial 检查残留容器。

适配代码在 `src/agentexp/agents/` 和 `src/agentexp/benchmarks/`。已有库支持的 Benchmark 优先直接引用或薄适配；自定义 Benchmark 也使用同一 Task 接口。只有需要维护代码的基准才创建模块或目录，数据集另存于忽略版本控制的 `datasets/`。

### Terminal-Bench 2.1

使用[官方 2.1 题集](https://github.com/harbor-framework/terminal-bench-2-1)，固定 revision `7131e4375048a0e408a8fb404b5f499d726b695b`，包含全部 89 题。注册入口为 `terminal_bench_2_1`；未设置 `task_ids` 时选取全部任务，实验可以选择子集。官方 Harbor 0.23.0 在 `.harbor-venv` 内运行，不替换 DeepSWE 的 Pier，也不改变主环境中的 LiteLLM 版本。

```powershell
python -m venv .harbor-venv
.harbor-venv\Scripts\python.exe -m pip install -c constraints-terminal-bench-windows-py313.txt -r requirements-terminal-bench.txt
git -c core.autocrlf=false clone https://github.com/harbor-framework/terminal-bench-2-1.git datasets/terminal-bench-2-1
git -C datasets/terminal-bench-2-1 checkout 7131e4375048a0e408a8fb404b5f499d726b695b
.venv\Scripts\python.exe -X utf8 -m agentexp validate configs/experiments/terminal_pilot.yaml
.venv\Scripts\python.exe -X utf8 -m agentexp run configs/experiments/terminal_pilot.yaml
# 小样本验证后，独立执行全量实验：
.venv\Scripts\python.exe -X utf8 -m agentexp run configs/experiments/terminal_full.yaml
```

已有独立环境或数据目录时不重复创建/clone。小样本选择 `fix-git`、`openssl-selfsigned-cert`、`log-summary-date-ranges`，覆盖 Git 恢复、系统配置和数据处理；这三题均保留官方 900 秒 Agent 时限。全量实验保留各题自身时限与资源要求，不把所有题都改成 900 秒。两个实验继续引用共享 Agent/模型注册配置，默认并发 1、每题 1 次，不额外限制总 Token 或轮次。

Inspect 执行真实 Agent 并记录模型与工具轨迹；Harbor 创建容器并执行原始 `tests/test.sh`，读取官方 reward。测试文件和参考解不进入 Agent 输入。Terminal-Bench 按任务环境状态验收，不套用 DeepSWE 的“提交 Git commit 后收集补丁”规则；任务本身要求提交时才需要提交。禁止人工帮助的策略继续生效。标准报告、每题 Lifelong SQLite 和官方运行产物均在原有 `eval_results/<run_id>/` 下，Harbor 日志位于 `artifacts/ab-tb-*/`。

命令监督需要 Python 3 标准库与 Linux `/proc`。Terminal-Bench 的部分官方镜像是未安装 Python 的 Ubuntu/Debian；适配器在 Harbor 的 Agent 准备阶段检查，缺少时通过 apt 安装 `python3`（关闭推荐包），已有 Python 时不安装或升级。准备阶段有 180 秒安装时限，不占用官方 Agent 解题时限；安装输出与运行时版本保存在官方 trial 的 `agent/command-runtime-setup.json`。这会给缺少 Python 的任务容器增加该运行时，属于本适配器的环境条件，比较其他 Agent 时应一并说明；不会修改宿主环境、官方任务文件或评分脚本。安装失败仍报告基础设施错误。

这属于自定义 Lifelong Agent 的本地实验，不是 Terminus-2 的排行榜复现，也不会自动上传到 Harbor Hub。其成绩不能直接归因于底层模型。Docker、镜像、apt 源和任务运行依赖仍需满足各题要求；完整题集可选不代表所有镜像已在本机逐题验收。外部软件源可能变化，实际安装结果保留在上述日志中。

## 接入 Agent

入口是可导入的 `module:create_agent`，无需继承框架基类。实现示例见 [ReAct](src/agentexp/agents/react/__init__.py)。旧的 `agentexp.solvers.react:create_agent` 入口继续可用。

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
| `agentexp.benchmarks:gsm8k` | `inspect-evals==0.19.0` 官方 GSM8K，`fewshot/fewshot_seed/shuffle_fewshot`；保留官方提示词及 `match(numeric=True)`，选择 `match` + `accuracy` |
| `agentexp.benchmarks.deepswe:deepswe` | DeepSWE v1.1 固定任务目录与 revision；官方 Pier 环境和独立 verifier，选择 `deepswe_reward` + `mean` |
| `agentexp.benchmarks.terminal_bench:terminal_bench` | Terminal-Bench 2.1 固定任务目录与 revision；官方 Harbor 环境和 verifier，选择 `terminal_bench_reward` + `mean` |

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

给人阅读的 `report.md` 按“实验配置 / 实验记录”组织，展开冻结配置、完整题目、逐题评分与异常、模型用量、各工具调用和过程摘录，并保留 Evidence 链接。此展示不改变 `report.json` 的结构与统计口径；均值、已知用量和缺失覆盖会明确标注。失败分类只根据终止状态、终端异常和评分事实，不自动猜测根因。模型服务日志中的解码 TPS 按服务范围单列；无法关联到题目的计时不填作逐题 TPS。未保存的环境快照等历史数据显示为未知，不使用当前机器状态补写。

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

## 模型选择与配置复用

支持本地 LLM/VLM、LiteLLM 云端 LLM/VLM，以及已有 OpenAI 兼容服务。模型目录只导入 `text_gen` 且输出文本的变体；按输入能力标注 LLM/VLM，不导入图片/视频生成、TTS、ASR 或第三方 Agent。VLM 首先支持图片输入；视频、音频输入未接入。

列出 DreamArk 模型目录中的可选项（仓库根目录运行）：

```powershell
agent_benchmark/.venv/Scripts/python.exe -X utf8 -m agentexp models python/dreamark/backend/module/devtools/model_defaults.json
```

在实验的 `model` 中引用一个变体：

```yaml
model:
  catalog:
    path: ../../python/dreamark/backend/module/devtools/model_defaults.json
    variant: Qwen3.8-27B-UD-IQ3_S
    model_root: ~/.dreamark/models/artifacts
  server_path: C:/dev/llama-cpp-b10621-cuda13/llama-server.exe
  port: 18080
generation:
  max_tokens: 256
```

目录路径相对实验 YAML，`~` 表示用户目录。默认从模型目录旁的 `algorithm_default.json` 读取聊天参数，也可用 `catalog.algorithm_path` 指定。`model_root` 只用于查找目录声明的权重文件，要求唯一匹配；也可直接指定 `model_path`。VLM 同时查找权重旁的 `mmproj`，或显式提供 `mmproj_path`。缺少文件、匹配到多个版本时明确报错，不自动下载或猜选。

读取模型目录是可选的数据适配，不会启动 DreamArk 或读取它的内部数据库。它复用仓库默认配置，不自动同步产品会话或数据库中的临时覆盖。需要复现某次产品运行时，应将该次覆盖显式写入实验。配置优先级为：路由通用默认值 → 模型/算法目录 → 实验覆盖；`runtime_options`、`generation.extra_body` 和 `chat_template_kwargs` 按键合并。云端遵循下三层的映射：不把其未使用的 `top_k`、`enable_thinking` 自动发送到 LiteLLM，服务商的思考设置可显式配置。

开始实验时冻结最终配置、目录来源指纹、模型/视觉权重指纹、实际程序路径、启动参数和依赖版本。恢复只读原快照，不重新读取已变化的目录。

## 托管本地 LLM/VLM

程序查找顺序：`model.server_path` → `AGENTEXP_LLAMA_SERVER` → `DREAMARK_LLAMA_SERVER_BIN` → PATH。快照中固定实际路径。共享模型注册文件 [models.yaml](configs/models.yaml) 使用这台机器已确认的程序路径，其他机器需要修改。

独立配置仍可使用 `type: llama_cpp`、`model_name`、`model_path`、`context_size`、`n_gpu_layers`。`runtime_options` 支持当前目录使用的 Flash Attention、KV 类型、MTP、CPU 卸载、线程、batch、预热等原生选项，使用与目录一致的连字符名称。选项严格校验；模型路径、别名、监听地址、端口和进程管理参数不能通过它覆盖。

`modalities: [text, image]` 声明 VLM，要求 `mmproj_path`。自定义 JSONL 的输入可使用 Inspect 消息结构：

```json
{"id":"image-1","input":[{"role":"user","content":[{"type":"text","text":"描述图片。"},{"type":"image","image":"example.png"}]}],"target":"参考答案"}
```

本地图片路径相对 JSONL 文件，准备时转为 data URI 并写入冻结数据，恢复不再依赖原图片；也支持直接使用 data URI。远程图片 URL 保存地址，其内容可能变化；需要可复现输入时使用本地图片。模型未声明图片能力时拒绝图片样本。

每个变体启动独立服务，同一变体的多个基准共用服务。`model.cache_prompt` 控制前缀缓存，`runtime_options.warmup` 控制预热，`model.stream` 控制流式请求。独立手写配置保留原默认值（均关闭）；导入下三层目录时启用流式、提示词缓存并继承预热设置。流式本地请求显式要求 usage。启动后验证上下文、模型身份并记录 `/props`；只清理本框架拥有的进程。`execution.concurrency` 是在途样本上限，与 `runtime_options.parallel` 的服务 slot 数不同。

## LiteLLM 云端模型

云端模型同样在实验的 `matrix.models` 中按目录 ID 选择，例如 `cloud-openrouter-xiaomi-mimo-v2.5`；按目录声明的 `api_key_env` 设置凭据，无需另建云端实验格式。需要命名覆盖时，在 `configs/models.yaml` 的 `profiles` 下填写以下结构（`model` 与 `generation` 放在所命名的 profile 内），再在矩阵中选择该 profile 名称：

```yaml
model:
  type: litellm
  model_name: openrouter/xiaomi/mimo-v2.5
  api_key_env: OPENROUTER_API_KEY
  modalities: [text, image]
  stream: true
generation:
  temperature: 1.0
  max_tokens: 256
```

LiteLLM SDK 在 Inspect 的模型接口内运行，转换图片、工具、回复和 usage；不新增代理服务。可选 `base_url` 覆盖端点。超时使用 `model.request_timeout_seconds`，未指定则使用执行配置；目录导入保留端点超时（目录默认 60 秒）。Inspect 管理重试，关闭 SDK 的重复重试和响应缓存，不自动换模型、不静默删除不支持的参数。SDK 特有生成参数放在 `generation.extra_body`，不能覆盖协议、凭据或重试控制。

日志保存 LiteLLM 归一化的请求/响应、流式块和 usage，来源标注 `litellm_normalized`，不声称这是服务商原始 HTTP 数据。流式 SDK 自行估算的 Token 另存 `estimated_usage`，不充当实测 Token 或计费依据。费用仍使用实验冻结的费率文件。API Key 仅通过环境变量读取并脱敏。

固定兼容组合为 Inspect AI 0.3.258、OpenAI SDK 2.54.0、LiteLLM 1.95.0；可选 Inspect Evals 0.19.0。选择该组合是因为新版 Inspect 的 OpenAI SDK 3 接口与 LiteLLM 的 `<3` 约束冲突；升级必须重新验证依赖和回归测试。LiteLLM 首次导入可能下载 tokenizer 数据，离线部署须预先准备；费用核算不依赖动态价格表。

## 无人值守与恢复

操作系统调度调用 [scheduled_run.py](scripts/scheduled_run.py)，不需要常驻框架服务：

```powershell
.venv\Scripts\python.exe -X utf8 scripts/scheduled_run.py configs/experiments/arithmetic_pilot.yaml --output-root eval_results --max-resumes 3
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

PR 自动运行 `.github/workflows/ci.yml` 中的 `agent-benchmark-ci`，与后端
`python-ci` 使用独立环境。该任务采用 Windows / Python 3.13 和
`constraints-windows-py313.txt`，安装 `test,benchmarks,lifelong` 依赖后检查
依赖一致性并运行本目录测试。暂不按改动路径过滤，以覆盖 Agent 内核或模型目录
变化对适配器的影响。真实模型评测不在该任务中执行，Docker 专项测试保持关闭
（`AGENTEXP_TEST_DOCKER=0`）。是否阻止合并由目标分支的 ruleset 单独配置。

```powershell
.venv\Scripts\python.exe -X utf8 -m pytest tests -q
.venv\Scripts\python.exe -m pip check
```

测试范围和当前验证边界见 [VALIDATION.md](VALIDATION.md)。首次接入实际 Agent、标准任务或模型服务后，都需要验证输入输出、工具、官方评分、证据完整性、状态隔离以及异常 / 取消 / 崩溃恢复，再扩大实验规模。

可复用的实机检查脚本位于 `scripts/`，均接收实验配置，不另维护模型路径。下面的 DeepSWE 检查不调用模型；三种模式分别检查干净仓库的官方得分、运行中的取消，以及超时回收和后续命令：

```powershell
.venv\Scripts\python.exe -X utf8 scripts/verify_deepswe.py configs/experiments/coding_pilot.yaml --task abs-module-cache-flags
.venv\Scripts\python.exe -X utf8 scripts/verify_deepswe.py configs/experiments/coding_pilot.yaml --task abs-module-cache-flags --mode cancel
.venv\Scripts\python.exe -X utf8 scripts/verify_deepswe.py configs/experiments/coding_pilot.yaml --task abs-module-cache-flags --mode timeout
```

`scripts/compare_local_runtime.py <experiment.yaml> --preset <router_models.ini>` 顺序启动两个自有本地服务，比较同一程序下实验配置与已有产品 preset 的输出及属性；不会连接产品正在运行的服务。`scripts/verify_vlm.py <experiment.yaml>` 读取所选模型，使用基础 ReAct 和白色图片执行一次独立验收。实验选中多个变体时，两者都需要 `--variant <id>`；VLM 检查要求所选模型声明图片输入能力。这两个脚本会调用模型。所有实机检查结果均写入实验的输出根目录。

`.test-tmp/`、`.pytest_cache/` 和源码/测试的 `__pycache__/` 是可再生成的开发产物。`.venv/`、`.pier-venv/`、`datasets/` 是运行依赖；`eval_results/` 是实验记录，不与缓存一起删除。
