# Agent Benchmark 迁入

日期：2026-11-25（America/Los_Angeles）。

Agent Benchmark 从 AIOS 独立到本仓库的 `refactor/import-aios-benchmark` 分支。项目源码、测试、配置、依赖锁、样例数据和原有验证记录迁至仓库根目录，运行适配在迁移后继续。

## 来源与历史

- 来源仓库：[DreamSoul-AI/aios](https://github.com/DreamSoul-AI/aios)。
- 来源提交：[`0c7be81c9bf24960aae916feaa012c3bcede34aa`](https://github.com/DreamSoul-AI/aios/commit/0c7be81c9bf24960aae916feaa012c3bcede34aa)。
- 归档标签：[`archive/agent-benchmark-before-extraction-2026-11-25`](https://github.com/DreamSoul-AI/aios/tree/archive/agent-benchmark-before-extraction-2026-11-25/research/agent_benchmark)。
- 历史路径：`agent_benchmark/`、`research/agent_benchmark/`，均映射到目标仓库根目录。
- 抽取工具：git-filter-repo 2.47.0，保留提交说明原文与编码，按路径过滤，剪除过滤后为空的提交。
- 提取后的源码提交：`af3e4b3b21884424715518ef3fb731a37991a095`。
- 30 个保留提交的作者、提交者、各自时间和说明逐一核对一致；新旧编号见[提交映射](<../migration/commit-map.tsv>)。

新分支还连接了本仓库原 `main` 的基线提交 `c63875e79cc3d936de9ff6640210d9a973a08f7c`。连接使用迁入框架的工作树，原模板通过基线历史保留。`main` 继续指向原提交，后续合并另行处理。

## 本次范围与后续

本次迁移包含 68 个受 Git 管理的项目文件，清单与摘要见[源文件清单](<../migration/source-files.json>)。README 更新了仓库根目录用法及来源入口，原验证文档保留历史路径和结果。

本分支采用手动验证方式，保留测试代码，不配置 CI。后续在本仓库处理 Ollama 接入、模型配置和运行修复；现有配置仍包含 AIOS 模型目录及本机 llama-server 路径。运行状态为待适配、待验证。

原 `agentexp` 本地四份设计稿未纳入迁移。AIOS 的 `research/agent_experiments/` 继续在原仓库维护；旧根目录 `agent_benchmark/` 的环境、评测结果和账户状态继续在本地保留，后续单独处理。

完整性核对见[迁移运行记录](<../运行记录 Run Record/2026-11-25 Agent Benchmark 迁移核对.md>)。
