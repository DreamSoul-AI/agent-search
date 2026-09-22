# 实现与验证记录

环境：Windows，Python 3.13.12，UTF-8 模式；Inspect AI 0.3.266，Inspect Evals 0.21.0。完整依赖组合保存在 `constraints-windows-py313.txt`。

## 已验证

验收命令（仓库根目录）：

```powershell
agent_benchmark/.venv/Scripts/python.exe -X utf8 -m pytest agent_benchmark/tests -q
agent_benchmark/.venv/Scripts/python.exe -m pip check
agent_benchmark/.venv/Scripts/python.exe -X utf8 -m agentexp validate agent_benchmark/configs/example_experiment.yaml
```

27 项测试通过，覆盖：

- 原生 Inspect 驱动 ReAct、HTTP Chat Completions 请求、真实 arithmetic 工具执行、多变体和多 epoch；参数一致性、轨迹及 Token 计量。
- 每轮独立 Agent 状态、产物导出、评分后工作区清理。
- 样本失败后继续后续基准；已经结束的错误单元不因 resume 重跑。
- 超时触发适配器清理；Token 与轮次预算停止工具循环；清理失败阻止后续单元。
- 运行中的证据覆盖缺口不会被能力声明掩盖。
- 强制终止独立 Runner 后，在新进程恢复；已完成样本不重新调用模型，调用 ID 去重，丢失的请求用量标为未知，恢复尝试从独立重复指标中排除。
- 官方 GSM8K 零样本 / few-shot 提示词和数值评分器保留；执行使用冻结数据及协议，不重复加载数据。
- Agent 与 Evaluator 的 Token / API 费用分账，以及 provider 原始 usage 留存。
- 已知测试凭据在事件与文本产物中脱敏；指标实现变化时拒绝调用；共同题目子集上的比较与百分点差异。
- 无需重新执行 Agent 的独立报告重建，报告版本不覆盖。
- 跨进程锁、调度恢复优先、恢复次数上限、取消后停止自动执行、已结束错误实验与下一次新实验的区分。
- 托管服务冷启动、模型属性核验、变体间重启、只清理自有进程和 PID 复用保护。

## 验证边界

HTTP 测试使用本地可控服务，验证实际传输、Inspect 调度、工具和计量，不调用收费模型。GSM8K 使用官方任务实现与小型内存数据，验证协议，未下载或评测官方全量数据。托管模型生命周期使用可控进程替身，未验证实际 GGUF 推理、GPU 卸载、显存占用或特定 llama.cpp 二进制构建。

真实 Lifelong Agent、其他 Benchmark、Docker / 外部进程桥接须完成各自的小样本接入验收。当前未侵入现有 Agent，也未将其简单包装后宣称已经完成接入。首次运行使用独立任务状态协议，不包含跨任务学习、记忆连续性 Benchmark 或显著性检验。

Windows 调度 XML 是部署模板，未在用户系统中注册周期任务。可协作异步取消已通过超时路径验证；系统级 Ctrl+C、关机与第三方子进程取消行为仍需在具体部署组合中验证。

Inspect Evals 依赖导入时有一条 Pydantic 弃用警告，不影响上述测试；没有修改第三方库以隐藏警告。
