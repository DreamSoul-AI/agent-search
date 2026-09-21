# 验收记录

验证日期：2026-09-21。

各环境位于本目录，未修改 DreamArk 应用环境、下三层或 Lifelong ReAct 产品代码。

| 环境 | 版本与用途 |
|---|---|
| `.venv` | Python 3.13.12、Inspect AI 0.3.266、OpenAI SDK 3.16.2；核心框架和回归测试。 |
| `.venv-inspect` | Python 3.13.12、Inspect AI 0.3.250、Inspect Harbor 0.7.3、Inspect Evals 0.17.0、OpenAI SDK 2.54.0；原生任务提供方。 |
| `.venv-evalscope-py312` | Python 3.12.14、EvalScope 1.12.0；原生 Benchmark 与 AgentRunner / AgentStrategy。 |

三个环境的 `pip check` 均通过。依赖组合见 `requirements-inspect.txt` 与 `requirements-evalscope.txt`，没有通过忽略依赖约束进行混装。

## 自动测试

```powershell
.venv\Scripts\python -X utf8 -m pytest tests -q
.venv-inspect\Scripts\python -X utf8 -m pytest tests/test_inspect_backend.py tests/test_native_react.py -q
.venv-evalscope-py312\Scripts\python -X utf8 -m pytest tests/test_evalscope_backend.py -q
```

核心全量回归：**115 passed，7 skipped，438.68 秒**。跳过的 7 项依赖 EvalScope，已在其独立环境执行；EvalScope 专属回归共 **17 项通过**。Inspect 固定依赖环境的原生桥接与 ReAct 回归共 **27 项通过**。

最后修正黑箱 Agent 能力标注及原生 split 配置校验后，重新运行 Inspect 桥接与原生框架回归：**27 passed，60.46 秒**。源码编译检查与 `git diff --check` 通过。

| 场景 | 已验证内容 |
|---|---|
| 独立安装 | Editable 安装、CLI 运行、wheel 构建、依赖一致性检查。 |
| Inspect 集成 | 实际 Solver / Scorer、模型调用、Token、`.eval` 身份和样本映射。 |
| 原生 Benchmark | 同一入口更换 Inspect Task；EvalScope 实际运行 `general_mcq` 与 `general_qa`；动态注册新 Benchmark 不修改核心代码。 |
| 原生 Agent | Inspect 原生 ReAct、原生 Solver、通用 Agent 与显式工具工厂；EvalScope 原生 ReAct、External AgentRunner 及真实本地 HTTP Bridge。 |
| HTTP 模型通路 | 本地兼容 API 服务经过真实 SDK；核对请求路径、模型 ID、temperature、用量与评分，参考答案不进入请求。 |
| Benchmark | 自定义 JSONL、GSM8K 原始答案提取协议、交互计数器初始化/动作/终态评分与恢复。 |
| 插件扩展 | 独立安装的测试插件跨工作进程发现；新增 Metric 使用已有证据重算。 |
| 恢复与计量 | 整批原生结果原子导入；已完成运行不重放；未知执行保留待核实；报告恢复不改写实际运行时间。 |
| 状态与控制 | Variant / 重复 / 序列隔离；私有环境快照隔离；模型 fallback 和受其影响的继承状态不进入受控性能比较。 |
| 取消与人工 | 实际工作进程停止；等待释放槽位；响应只消费一次；禁止介入不能绕过；请求不冒充实际介入。 |
| 报告 | 不覆盖旧快照；官方多指标原样保留；未知用量、耗时、人工介入不填零；部分覆盖率、任务与日志摘要、配对比较。 |
| 周期调度 | queue/skip、并发暂停、启动去重、基础设施失败暂停、缺失最终报告恢复；原生空样本失败也计入暂停阈值。 |
| 存储隔离 | 独立解释器；并发首次初始化 SQLite 无冲突；只列出插件不创建账本。 |

测试使用真实底座库和原生日志；本地 mock 模型、协议样本及测试插件只验证运行正确性，不代表真实 Agent 性能。

## 上游数据与 CLI

```powershell
.venv\Scripts\agentexp run examples/inspect-gsm8k.yaml
```

已分别通过 Inspect Evals 和 EvalScope 的原生 GSM8K 入口自动加载上游数据，各以 mock 模型完成两个样本，保留原生评分、日志及统一报告。无需先手工准备本框架格式的数据文件。

| CLI 示例 | 实验 / 报告 |
|---|---|
| `inspect-gsm8k.yaml` | `exp_7e8bb0814459454f` / `report_34fa770558ac43b0` |
| `evalscope-gsm8k.yaml` | `exp_3a70614bf4414b30` / `report_d6cd3cd673954234` |

`inspect-deepswe.yaml` 已通过配置和依赖预检，Inspect Harbor 目录实际发现 137 个任务，包含该任务。预检不运行模型、不启动沙箱，不等于环境执行验收。

测试数据与报告保存在 `.test-runs/` 等本地输出目录，不纳入源码版本管理。

## 未进行的验收与边界

- 按用户要求，本轮不做真实模型验收，不新增 Lifelong 专属接口；后续由用户使用“下三层 + Lifelong ReAct”测试。
- DeepSWE 1.1 的 Inspect Harbor 原生任务已能通过通用入口选择；当前 Docker daemon 未运行，未完成 DeepSWE 容器和官方 verifier 的实际任务验收。
- 未逐一运行上游目录中的所有 Benchmark。通用入口不限制名称，实际运行仍取决于上游实现、依赖、数据权限及环境。
- 原生路径目前不提供跨题状态继承、框架人工等待检查点或外部沙箱停止保证；不支持的强制要求会在预检中拒绝。
- EvalScope 原生缓存不单独保留原始题目输入。缺少原始输入和冻结数据摘要时，保留官方成绩，不据题号生成逐题配对结论。
- 成本只按配置费率估算模型调用；未提供环境、工具和供应方完整账单。未知的观测不作为已测得的零。

以上边界及接入方式见 [README.md](README.md)。
