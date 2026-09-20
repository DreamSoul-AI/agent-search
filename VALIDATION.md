# 验收记录

验证日期：2026-09-20。

环境：Windows，Python 3.13.12，Inspect AI 0.3.266，OpenAI SDK 3.16.2。依赖安装在本目录独立 `.venv`；DreamArk ReAct 的可选核心依赖也仅安装在该环境。

## 自动测试

```powershell
.venv\Scripts\python -X utf8 -m pytest tests -q
```

最终完整执行结果：**72 passed，292.18 秒**。

| 场景 | 已验证内容 |
|---|---|
| 独立安装 | Editable 安装、CLI 运行、wheel 构建、依赖一致性检查。 |
| Inspect 集成 | 实际 Solver / Scorer、模型调用、Token、`.eval` 身份和样本映射。 |
| 现有 Agent | 真实 DreamArk 公共 ReAct 程序接入 Inspect；原生工具请求通过受控环境。 |
| HTTP 模型通路 | 本地兼容 API 服务经过真实 SDK；核对请求路径、模型 ID、temperature、用量与评分，参考答案不进入请求。 |
| Benchmark | 自定义 JSONL、GSM8K 原始答案提取协议、交互计数器初始化/动作/终态评分与恢复。 |
| 插件扩展 | 独立安装的测试插件跨工作进程发现；新增 Metric 使用已有证据重算。 |
| 恢复与计量 | 已确认执行不因评分失败重跑；失败重试保留全部用量；未知执行不自动重放。 |
| 状态与控制 | Variant / 重复 / 序列隔离；私有环境快照隔离；模型 fallback 和受其影响的继承状态不进入受控性能比较。 |
| 取消与人工 | 实际工作进程停止；等待释放槽位；响应只消费一次；禁止介入不能绕过；请求不冒充实际介入。 |
| 报告 | 不覆盖旧快照、指标版本漂移检查、缺失计量、缓存计数、部分成本、配对统计和分母。 |
| 周期调度 | queue/skip、并发暂停、启动去重、基础设施失败暂停、缺失最终报告恢复。 |

测试插件和本地 HTTP 服务都是验收工具，不作为真实 Agent 性能样本。

## CLI 样例

```powershell
.venv\Scripts\agentexp run examples/smoke.yaml
```

最终版本样例实验：`exp_1aa72b3229434a44`；报告：`report_280d6203b01c45a9`。

两个 Trial 均完成执行和评分，保留原始证据、Inspect 日志、Markdown 与 JSON 报告。mock provider 没有正确回答题目，官方得分为 0；这是有意保留的执行成功、任务答错场景。费率未提供，费用显示不可用。

生成数据位于 `.agentexp/`，不纳入源码版本管理。

## 尚未进行的性能验收

- 未连接用户选定的真实模型服务，也未提交真实模型的完整标准基准成绩。
- GSM8K 测试使用协议样本验证适配正确性，不替代固定版本官方数据集上的实验。
- 已实现通用状态协议及 DreamArk ReAct 适配器；没有把现有 Lifelong 产品运行时包装成一个未经验证的受控适配器。
- 严格 Token 预留预算、外部环境停止确认及完整环境/工具账单只在具备对应能力时才能承诺；当前不支持的强制条件会拒绝运行，观测缺失会在报告中明确标记。

以上边界及接入方式见 [README.md](README.md)。
