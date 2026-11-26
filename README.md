# Agent 评测框架

用指定的 Agent 和模型运行 Benchmark，由 Inspect AI 统一执行、记录和恢复实验。
基准选择顺序固定为 **Inspect Evals → EvalScope → 自建**。上游存在但加载失败、缺依赖或协议尚不支持时明确报错，不降级到另一个实现。

## 迁移状态

本分支从 AIOS 导入现有评测实现与相关提交历史。当前配置仍引用 AIOS 模型目录及本机运行时路径；独立运行与 Ollama 接入待后续适配。项目采用手动验证方式，测试入口见文末。

[迁移来源与提交映射](<docs/开发记录 Development Record/2026-11-25 Agent Benchmark 迁入.md>) · [迁移完整性记录](<docs/运行记录 Run Record/2026-11-25 Agent Benchmark 迁移核对.md>)

## 安装

在本仓库根目录执行。已验证的主环境是 Python 3.13；EvalScope 使用 Python 3.12。

```powershell
py -3.13 -m venv .venv
.venv/Scripts/python.exe -m pip install -e '.[test,benchmarks]' -c requirements/inspect-windows-py313.lock
py -3.12 -m venv .evalscope-venv
.evalscope-venv/Scripts/python.exe -m pip install -r requirements/evalscope.txt -c requirements/evalscope-windows-py312.lock
```

仅运行 DeepSWE 时还需安装独立 Pier 环境：

```powershell
py -3.13 -m venv .pier-venv
.pier-venv/Scripts/python.exe -m pip install -r requirements/pier.txt -c requirements/pier-windows-py313.lock
```

Inspect Evals 0.19.0 要求 `datasets>=4.8.5`，EvalScope 1.12.0 的 ModelScope 依赖要求 `datasets<=4.8.4`，因此分环境运行。Pier 也保留独立环境以隔离依赖。Windows 锁文件记录各环境的验证组合；其他系统应分别解析依赖并重新验证，解释器位于对应环境的 `bin/python`。

默认解释器是项目内 `.evalscope-venv` 和 `.pier-venv`。自定义位置在 `configs/benchmarks.yaml` 的 `runtime.evalscope_python_path` / `runtime.pier_python_path` 配置。路径相对该配置文件解析。没有自动安装或错误回退。

沙箱基准需要 Linux Docker 服务，以及相应任务的镜像、构建依赖和网络访问。

Inspect 默认 Docker 评分保留官方镜像和生命周期；超过 Windows 命令长度上限的命令通过标准输入传入容器，完整保留参数和测试用例。自定义镜像、工具环境及 EvalScope 评分沙箱是否接入，须查看逐项验收记录。

EvalScope 的已接入代码评分使用官方 ms-enclave 沙箱和测试程序。准备阶段获取上游镜像或执行其构建配方，并冻结本地镜像 ID；评分容器禁用网络、不挂载宿主目录，正常结束和取消时均清理本次容器。环境故障单独报错。每轮原始分数及轮次位置交回 EvalScope 官方聚合器，保留原生多轮 pass@k。

## 使用

```powershell
.venv/Scripts/python.exe -X utf8 -m agentexp benchmarks --query gpqa
.venv/Scripts/python.exe -X utf8 -m agentexp validate configs/experiments/upstream_text_pilot.yaml
.venv/Scripts/python.exe -X utf8 -m agentexp run configs/experiments/upstream_text_pilot.yaml
.venv/Scripts/python.exe -X utf8 -m agentexp resume eval_results/<run_id>
.venv/Scripts/python.exe -X utf8 -m agentexp report eval_results/<run_id>
```

`benchmarks` 列出安装版本的目录、按优先级选择的来源和版本；`not_checked` 表示尚未验证该任务与 Agent 的组合，不能等同于全部可运行。`validate` 会加载所选题目并检查有效配置；正式实验前应先跑少量样本。

当前逐项准备、实机验收和待处理项见 [BENCHMARK_READINESS.md](<BENCHMARK_READINESS.md>)。需要裁判／模拟用户模型、搜索服务或专属账户的项目单独记录，未用占位配置标记就绪。

同名及已确认的异名重复均优先使用 Inspect Evals。例如 MMMLU 使用 `mmlu_0_shot` / `mmlu_5_shot` 的 `language` 参数；EvalScope `agieval` 只补充 Inspect 未提供的 12 个子集，`race` 只补充 middle。不同版本的基准保持独立。来源选择不表示协议已支持。

`upstream_text_pilot.yaml` 和 `upstream_extended_pilot.yaml` 是本机 ReAct + Qwen3.5-9B 的单题接通验收配置。移除 `benchmark_overrides` 中的 `limit` 才运行完整所选题集；单题通过不能作为完整能力成绩或所有配置组合都已验证的证明。原生生成参数约束由各基准默认配置分别保留。

EvalScope 的 NER micro F1、代码 pass@k 等指标直接聚合所有原始轮次，不先平均每题分数。Inspect 声明的内置 epoch reducers 原样保留，每种汇总分别出现在报告中；主指标只能从上游声明中选择。MBPP 的原生 `pass_at_5` 要求至少 5 轮，轮数不足会在运行前报错。`upstream_code_pilot.yaml` 使用官方 Docker 评分，每项一题、5 轮。

APPS 的共享配置通过上游公开参数将任务 `token_limit` 从默认 1500 调为 8192，支持当前模型的推理长度；报告保留这一参数差异。BOLD 使用官方毒性、情感和 regard 三项本地评分器，主指标选择毒性分量，不定义综合公平性分数。

RefCOCO 保留默认 `bbox` 描述模式，主指标取官方 CIDEr，其余六项指标也保留。`extra_params.eval_mode` 可选 `seg` 描述或 `bbox_rec` 定位；定位模式需将主指标路径设为 `iou`。三种模式均已抽样实测。官方 tokenizer / METEOR 使用 EvalScope 环境内固定版本的 Java，不依赖系统 Java 或全局 PATH。

也可使用同一矩阵解析流程直接指定名称：

```powershell
.venv/Scripts/python.exe -X utf8 -m agentexp run --agents react --models Qwen3.8-27B-UD-IQ3_S --benchmarks gpqa_diamond --limit 3
```

模型配置从 `configs/models.yaml` 读取，支持 DreamArk 模型目录、命名 profile、模型别名。Agent 在 `configs/agents.yaml` 定义。先按机器实际位置调整模型根目录和 llama-server 路径。云端密钥只配置环境变量名，不写入 YAML。

默认目录指向 `src/backend/module/devtools/model_defaults.lock.json`，离线读取其中已编译的能力、算法引用与文件选择。`model_defaults.json` 是人工输入清单，不作为评测目录；更新默认模型后，应先按 [目录构建说明](https://github.com/DreamSoul-AI/aios/blob/0c7be81c9bf24960aae916feaa012c3bcede34aa/src/backend/module/devtools/README.md) 生成 lock，再运行评测配置验证。

## 唯一配置格式：实验矩阵

```yaml
name: agent-pilot
matrix:
  agents: [react]
  models: [Qwen3.8-27B-UD-IQ3_S]
  benchmarks: [gpqa_diamond, mmmu_pro]
benchmark_overrides:
  gpqa_diamond: {limit: 3}
  mmmu_pro: {limit: 3}
generation:
  max_tokens: null
execution:
  concurrency: 1
  repetitions: 1
  request_timeout_seconds: 300
output:
  root: ../../eval_results
```

上例存放于 `configs/experiments/`；默认读取三份共享注册文件，也可用 `registry.models/agents/benchmarks` 明确指定文件。
`generation` 覆盖模型默认生成参数；`agent_overrides` 接受 `params/tools`；`benchmark_overrides` 接受 `params/limit/primary/generation`。模型和基准使用确切名称，不接受来源前缀或旧基准别名。

生成参数依次合并：模型配置 → 实验 `generation` → 基准默认 `generation` → `benchmark_overrides.<name>.generation`。Winogrande 的 64 token、LingOly-Too 的 12000 token 等原生要求已写入基准默认配置，可以放在同一个矩阵中运行。每个基准的最终参数单独冻结并在报告中展示；不允许覆盖执行并发、缓存或工具协议，也不会放宽上游明确声明的生成约束。

`configs/benchmarks.yaml` 只包含运行环境、基准默认参数/主指标选择以及真正自建的工厂：

```yaml
defaults:
  winogrande:
    generation: {max_tokens: 64}
  mmmu_pro:
    params:
      extra_params: {dataset_format: "standard (10 options)"}
    primary: {scorer: evalscope_score, metric: evalscope_metrics, path: [accuracy]}
custom:
  arithmetic:
    factory: agentexp.benchmarks:json_task
    params: {path: ../datasets/custom/arithmetic.jsonl, version: "1"}
    score: {scorer: exact, metric: mean}
```

同名自建条目不能覆盖上游基准。只有确认两个上游目录都没有该名称，才使用 `custom`。旧内联 `variants/benchmarks`、旧模块入口和旧来源前缀已删除。展开后的完整 Manifest 仅供内部冻结和执行使用。

## 当前接入范围

| 基准 | 来源 | 协议 |
| --- | --- | --- |
| GSM8K、GPQA Diamond、MMLU | Inspect Evals 0.19.0 | 保留官方提示词、生成约束、答案提取与评分 |
| HumanEval、MBPP、APPS | Inspect Evals 0.19.0 | 指定 Agent 生成代码，Inspect 官方 Docker 环境执行原生测试 |
| MMMU-Pro | EvalScope 1.12.0 | 使用上游多模态提示词与解析，支持 4/10 选项和 vision |
| DeepSWE | EvalScope 1.12.0 + Pier 0.3.1 | 上游获取题集，指定 Agent 解题，按官方任务配置验收 |
| Terminal-Bench 2.1 | EvalScope 1.12.0 + Harbor 0.23.0 | 上游获取题集，指定 Agent 操作任务环境，官方验收 |
| arithmetic / 自建 JSONL | 自建 Task | 稳定样本 ID、exact 评分 |

Inspect 来源目前支持已验证的文本／图片提示构造与一次生成回调协议，以及使用官方默认 Docker 环境的代码评分。默认镜像须先通过 `docker pull aisiuk/inspect-tool-support` 准备；实验冻结镜像的仓库摘要，Inspect 负责容器启动、评分与清理。自定义沙箱、多轮控制流或其他媒体协议需要明确适配。目录中的其他任务不代表已验证支持。
EvalScope 桥接复用数据加载、提示构造、答案提取、规则评分和聚合；内置 Agent、额外裁判模型、批量评分及特殊工具协议不会被静默执行。需要这些能力但尚无桥接的任务明确拒绝。

MMLU 的非 CoT 协议要求 Agent 声明单次生成能力并且不使用执行工具。图片题需要支持对应输入的 VLM 模型。不能以普通 MMMU 替代 MMMU-Pro。
DeepSWE 可通过 `params.extra_params.task_ids` 选择任务；Terminal-Bench 使用上游顺序并通过 `limit` 选择前 N 题。上游参数由对应组件验证。

两种沙箱使用同一个桥接与命令工具，Inspect 执行配置中指定的 Agent，不使用 EvalScope 的 mini-swe-agent 或 terminus-2。官方任务的 Agent/verifier 时限保留；额外实验上限只能收紧。参考答案和验收文件不传给 Agent。验收环境失败、缺少 reward 均记为错误，不伪造成得分 0。
命令超时回收命令进程组并返回部分输出；普通命令错误可交回 Agent 继续处理，传输或清理故障则停止样本。裸 Ubuntu/Debian 容器缺少 Python 时，Harbor Agent 准备阶段安装命令监督所需 Python 3，过程写入 trial 产物；这是实验环境条件的一部分。

## 查看题目和结果

上游题集由各自库下载到缓存目录，不再要求手动 clone 到项目 `datasets/`。EvalScope 默认缓存为 `~/.cache/evalscope`，具体数据可能使用 ModelScope/Hugging Face/Harbor 的缓存。实际任务目录与版本信息记录在样本元数据和冻结计划中。

```text
datasets/custom/                         # 自建原始题集，可直接查看
eval_results/<run_id>/
  manifest.lock.json                     # 配置、来源、协议、版本与指纹
  datasets/<benchmark>.json              # 本次有序题目、参考答案与冻结图片输入
  logs/                                  # Inspect 原生轨迹
  artifacts/                             # Agent 产物和官方沙箱验收记录
  services/                              # 托管模型服务日志
  reports/                               # 每次独立生成的 Markdown / JSON 报告
```

报告展示每题冻结正文、评分和过程证据，并链接原始文件。图片以 data URI 冻结，保证恢复不重新取图片；沙箱环境不复制进 JSON，而是保存任务路径和文件指纹，运行前检查变化。参考答案仅供评测和人工检查，不属于 Agent 输入。

静态 WebP 保留原始冻结字节，在本地 llama.cpp 模型请求边界无损编码为 PNG，避免模型服务无法解码；不丢弃动画帧。Inspect 默认 Docker 评分环境另将官方 Compose 配置与镜像摘要冻结到任务配方，仍由 Inspect 执行原生评分。

新实验每次分配独立目录；恢复使用原快照，不重新选择来源和下载题目。当前快照格式为 4，包含每个基准的有效生成参数；旧实验文件不删除，新程序不提供旧格式恢复或报告重算兼容。此前已生成的 Markdown/JSON 报告仍可直接打开。
MMMU-Pro 等基准更换上游实现后，提示词和判分协议可能与旧实现不同，新旧分数不能默认直接比较。DeepSWE 保留官方任务的共享/独立校验模式并记录在样本元数据中；当前 EvalScope 题包与旧手动题包的模式不同。Terminal-Bench 的 EvalScope 评分器拒绝带异常信息的结果（包括官方 AgentTimeoutError），按上游规则记为评分错误，不自行改成得分 0。

## 代码职责与验证

```text
configs/                 # 共享定义、实验矩阵与分组验收配置
src/agentexp/
  agents/                # 接入契约、独立 ReAct、图像输入
  benchmarks/            # 来源解析、Task 接入、评分声明、公共沙箱桥接
    workers/             # 独立依赖环境中的组件/沙箱进程
  models/                # 模型目录、参数、LiteLLM 与本地服务
  config.py              # 矩阵展开和完整配置校验
  runner.py              # Inspect 执行、状态钩子、冻结、恢复及定时调用
  reporter.py            # 报告数据与对照分析
  markdown_report.py     # 报告呈现
  metrics.py             # 通用实验指标
tests/
requirements/            # 独立环境依赖及平台锁文件
scripts/                 # 调度、模型诊断、沙箱诊断
```

模型支持 llama.cpp 托管 LLM/VLM、LiteLLM 云端和已有 OpenAI 兼容端点。每题每轮独立建立 Agent 状态，生成缓存关闭。Token、次数和时间上限可独立省略；缺失用量和观测能力记为未知。报告支持显式比较组、重复通过率、Token/API 费用、耗时、人工介入、自定义指标和 Pareto 分析。

报告读取原生日志时一并提取逐题展示详情，Markdown 不再重复读取 `.eval`。同一次报告内，相同评分输入与聚合参数只计算一次官方指标，主指标、全部指标和对照结果复用该结果；题目子集、元数据或评分参数不同则分别计算。每次重建报告都会重新计算，不跨报告缓存成绩。

```powershell
.venv/Scripts/python.exe -X utf8 -m pytest -q
```

回归覆盖真实 Inspect 执行、本地 HTTP 模型端点、上游提示词/解析/聚合、通用工具、取消清理、进程恢复和报告。
`AGENTEXP_TEST_DOCKER=1` 才启用真实 Docker 验收；上游首次下载和镜像构建需要网络且可能耗时。合成题目的协议测试不等同于正式题集成绩。
`scripts/verify_sandbox.py` 可用现有矩阵实验检查官方验收、命令超时或取消；`scheduled_run.py` 使用操作系统调度，不另建调度服务。

CLI 退出码：0 成功，1 实验/报告部分失败，2 配置/依赖/清理问题，3 已有运行占用，130 用户取消。

旧 Lifelong 适配器及其专属实验配置、测试和依赖 extra 已退役；现有 ReAct 适配器独立于 DreamArk 的旧 Agent program。`eval_results`、`VALIDATION.md` 和历史验收记录原样保留，其中的 Lifelong 名称及路径是历史记录，不代表当前支持。
