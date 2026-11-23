# 实现与验证记录

## MMMU-Pro 准备超时调查（2026-11-01，未关闭）

适用基线：`codex/cleanup-for-dev` 的 commit 2 `eba1d79d190aaf2f08c31914d3f85e7da3c8440e`，源码树 `68b5954519d5802227e89a9384e8c9fa4c302cea`。全部操作在 `C:/Users/Administrator/.codex/worktrees/rebuild-baseline/aios`；测试使用该提交在本 worktree `.runtime` 内的独立快照，避免尚未提交的应用清理混入验收。工作区评测源码、测试与该基线无差异。后续提交暂停，没有 commit、amend 或 push。

**结论：完成了单独运行、前序测试和完整套件的对照，但未复现首次超时，根因仍未确定，没有实施推测性修复。后续通过记录不能用于将此问题标记为已修复。**

### 首次失败能证明什么

原完整运行结果是 163 passed、4 errors、0 skipped，360.80 秒。四个错误来自同一个模块级 `upstream_samples` fixture：三种 MMMU-Pro 模式和共享题目测试都依赖它，并非四次独立超时。该 fixture 使用内存中的合成题目和 8×8 图片替换外部数据，实际调用 EvalScope 的提示构造、图片处理和 worker 准备协议。

失败位置是 `tests/test_evalscope.py:49` 的 `subprocess.run(..., capture_output=True, timeout=90)`；父进程在 Windows `subprocess._communicate()` 等待 stdout 读取线程，约 90.02 秒后超时。这个位置只能说明没有及时读到子进程输出结束，不能区分子进程停在导入、准备、退出，还是输出管道仍被占用。原失败未记录子进程阶段或调用栈，无法事后还原这 90 秒的具体阻塞位置。

### 控制变量与测量结果

各组顺序执行，保留相同解释器、依赖和测试断言，准备时限始终 90 秒。临时目录、测试报告和诊断工具仅放在本 worktree `.runtime/mmmu-timeout-20261101`；只读复用已有依赖环境，没有修改主目录文件或共享依赖。

| 对照 | 结果 | 能得出的结论 |
| --- | --- | --- |
| 单独执行原准备脚本，保留 stdout/stderr 管道 | 原解释器路径 3.60 秒；新路径别名 4.55 秒，均返回 0 | 未复现单独启动或新路径本身导致的超时 |
| 原顺序的 12 项 composition 前序测试，再运行首个 MMMU-Pro 用例 | 13 passed；准备 4.72 秒 | 本次前序测试未触发阻塞 |
| 完整收集、子进程阶段记录、`-vv` | 167 passed，336.74 秒；准备 5.06 秒 | 完整收集与顺序在此条件下通过 |
| 前序测试加单个 MMMU-Pro，依次恢复 `-q`、原始子进程脚本、原始 `pytest.main()` 启动方式 | 每组 13 passed；准备 4.74、4.68、4.50 秒 | 没有发现输出模式或启动方式的独立致因 |
| 原始完整命令，保留父进程观测、移除子进程注入 | 167 passed，314.06 秒；准备 4.60 秒 | 原子进程在完整套件中也可正常返回 |
| 新建相同 Git 树快照，原始完整命令，不加载诊断插件，不注入子进程脚本，仅外部观察进程 | **167 passed、0 failed、0 errors、0 skipped，320.04 秒** | 本轮最终完整验证；仍不证明首次超时已修复 |

最终完整运行包含 `AGENTEXP_TEST_DOCKER=1` 的真实 Docker 代码评分测试；该用例通过，耗时 51.24 秒。9 条警告来自第三方 Pydantic 弃用提示，没有隐藏警告。各次完整结果分别保存，没有将定向结果拼接成全套通过。

### 耗时、前序影响与环境证据

子进程阶段记录显示，正常准备过程约 3.8–4.1 秒用于导入 Pillow/EvalScope/worker，三种模式准备合计约 0.4–0.45 秒；JSON 写出和 Python 退出钩子随即完成。正常完整运行中，三个协议测试正文各约 35.5 秒，调用真实评分、聚合和报告 worker，这部分不属于本次 90 秒 fixture 超时。

前序测试执行前后对环境变量逐项比较哈希，仅 `PYTEST_CURRENT_TEST` 随 pytest 阶段变化；没有观察到前序测试遗留环境变量修改。外部采样确认最终完整运行的准备子进程很快结束；之后抓取的父进程栈已位于测试正文的报告聚合，而非准备 fixture。对原准备脚本另做一次 Python 网络审计，未观察到 socket 连接或 DNS 请求；这只能描述该次运行，不能替首次失败排除网络问题。

首次失败运行的第一个配置测试约 18.70 秒，而本轮完整对照约 1.46–2.26 秒。这是首次运行状态不同的线索，但缺少当时 CPU、磁盘与子进程栈，不能据此认定缓存、磁盘或安全扫描是根因。对应时段的 System 与 Windows Defender 事件查询未找到匹配事件，也不能据此排除瞬时资源竞争。

### 处理方式与未完成事项

- 没有改动评测生产代码、fixture、断言或超时；没有跳过、删除测试，没有用缓存样本替代真实上游组件。
- 没有据“后续通过”提交修复。**待关闭项仍是：取得真实超时现场的子进程栈及资源记录，建立可验证的原因，再实施针对性修改和完整回归。**
- 已保留阶段记录插件和外部进程观察脚本，供再次出现异常时定位；它们仅为本地诊断工具，没有接入正常测试或 CI。
- 主评测依赖环境的 `pip check` 仍有既存 `openai-codex 0.162.1` 缺少 `openai-codex-cli-bin` 的问题；EvalScope 环境 `pip check` 通过。未观察到该缺包与本次 fixture 超时的关联，没有改动共享环境。

原失败证据：`.runtime/commit2-benchmark-20261101/benchmark-full.log/xml`。本轮分组证据：`.runtime/mmmu-timeout-20261101/summary.json`、各组 `parent.jsonl`/`child-stages.jsonl`/测试报告；最终原命令完整结果为 `fresh-uninstrumented/pytest.log`、`result.xml`、`command.json`，外部栈为 `parent-live-stack.txt`。首次运行与本轮日志均保留。本节保留关键事实，不依赖被 Git 忽略的原始日志才能理解问题状态。

写入本记录之前，按 commit 2 前保存的清单核对了 20,306 个文件/已删除路径/符号链接，全部保持原状。此次源码调查仅新增本地诊断产物；本记录和清理交接的状态补充为未提交文档修改。

## 上游目录配置与实机验收（2026-09-30，进行中）

本轮尚未完成全部基准的可运行验收。逐项状态与外部服务待办见 [BENCHMARK_READINESS.md](<BENCHMARK_READINESS.md>)，不能将目录收录、默认指标或数据准备成功当作“随时可测”。原始题库继续由上游管理缓存，所选题目在运行目录冻结；没有新增项目内的上游数据副本或逐基准 Python 模块。

本轮修正了异名基准的来源选择、图片资源冻结与 JPEG MIME 别名、DROP 的原生回调恢复、BBH / SAD 的枚举恢复、原生 epoch reducer、EvalScope NER 的完整 Score 元数据与 micro 聚合，以及含冒号的原生样本 ID 被二次解析为筛选条件的问题。单 epoch 报告同样执行官方 reducer，修复 BBEH 等指标对数值分数的要求。Windows 原子写入仅对短暂共享冲突进行有界重试，不退化为非原子覆盖。

上游题目与协议在同一实验中只准备、冻结一次，后续 Agent 从同一快照恢复。实机发现 DocVQA 和 LabBench 的原生随机排序使逐 Agent 重载取到不同题目，该修复保留一致性及篡改检查，同时减少重复加载。Lifelong 的评测提交约定明确要求将原生答案格式放入 `finish_task.answer`；不会将普通文本自动当作已提交答案。

依赖补齐后主环境与 EvalScope 环境的 `pip check` 均通过。IFEval 的 541 题及 IFBench 的 300 题已逐题调用官方规则评分，无缺少依赖的错误；这些固定文本规则检查不代表 Agent 能力成绩。ScienceQA 通过 EvalScope 原生参数使用作者链接的 HF 固定版本，4,241 道测试题已加载，保留原生评分及数据校验。

最新完整回归为 **162 passed、4 skipped、9 warnings**（291.22 秒）。4 项为需显式开启的 Docker 集成测试，新增 EvalScope Docker 测试已另行显式运行，确认正确答案、错误答案、真实代码超时和镜像缺失的区分。定向回归 65 项通过，另 1 项本地 HTTP 测试因代理连接失败，隔离重跑通过；完整回归将回环测试端点排除代理后全部通过。覆盖还包括原生多轮分数与位置保留、取消清理、WebP、IFEval、逐基准生成参数、同名评分器及共享指标恢复。历史快照的 169 个原生组件全部通过工厂恢复检查。

| 运行 | 实机结果与限制 |
| --- | --- |
| `20260930T011256-4bf5bbc7d9` | ReAct + 本地 9B，82 项文本基准各一题全部完成，无执行错误；81 项有标量主指标。BBEH 的旧报告受单 epoch reducer 缺陷影响，修复后另起运行复核，不篡改旧报告。 |
| `20260930T025925-2ed0fded0e` | ReAct 四项图片题完成；Lifelong 重复输出普通答案而不提交，一题超时后终止该次验收。报告保留超时、中断和未开始状态。 |
| `20260930T032018-2cb330d056` | 加入 16 轮上限后，ReAct 四项图片题完成，Lifelong 四项均正确记录为轮次受限；不能据此称该 Agent/9B 组合验收通过。 |
| `20260930T032812-c506e82f45` | ReAct / Lifelong + 本地 27B，四项图片基准共 8 个执行单元全部完成，均有官方主指标。Lifelong 正常调用图片分析与 `finish_task`。 |
| `20260930T034736-caedf13794` | 扩展文本组 64 项中 62 项完成且有官方主指标；BBEH 的单 epoch 聚合修复已由实机确认。CYSE4 Malware Analysis 首题 67,553 tokens 超过 32K 上下文，已移入长上下文实验；IFEval 暴露冻结后整数键恢复问题，仍需修复和重跑。此前直接规则检查不覆盖该冻结路径。 |
| `20260930T040149-f0e3ba1c91` | 图片组 36 项中 35 项完成且有官方主指标；RealWorldQA 的有效 WebP 图片被 llama.cpp 拒绝解码，修复后另起运行核验。 |
| `20260930T042428-5cd7671567` | Winogrande 按官方 64 输出 token 约束运行一题，执行与评分完成。 |
| `20260930T042506-34d668cb8a` | LingOly-Too 按官方生成参数运行一题，执行与评分完成；原生得分 0。 |
| `20260930T042709-7773e4b915` | CYSE4 MITRE FRR 按原生生成参数运行一题，执行与评分完成。 |
| `20260930T042738-b81dfee94e` | BFI 问卷 44/44 题完成；原生五维结果完整保留于 `metrics.primary.raw_value`，没有将人格维度合成为自造总分。 |
| `20260930T044915-7968e920ad` | 修复复验退出 0：IFEval / RealWorldQA / SURDS 两题 / HumanEval 共 5 题全部完成且有官方指标。IFEval 原生 final_acc=1，RealWorldQA=0，SURDS=1，HumanEval 官方 Docker verify=C；容器已清理，无同镜像容器残留。 |
| `20260930T045130-2155f2e849` | ArxivRollBench-Full、olmOCR 各一题及 ToolBench 8 条记录全部完成，官方主指标分别为 0、0.5、0；ToolBench 保留原生有效参考记录筛选。 |
| `20260930T045451-c13975c214` | 256K 上下文组 13 项各一题全部完成，12 项有标量主指标；多个请求超过 10 万 token，最高约 16.9 万。Math-Find 原生 exact=C，但缺少主指标选择，补充 exact/mean 后另起运行复验。未测试 LongBench-V2 的全部超长分桶。 |
| `20260930T051325-06c88a1e42` | 同一矩阵内 Winogrande、LingOly-Too、CYSE4 FRR、HumanEval、CC-OCR-V2 各一题全部完成，均有官方主指标。逐基准生成参数生效；CC-OCR-V2 原生得分约 0.88183。 |
| `20260930T051843-8c23d9b02f` | Math-Find 主指标修复复验完成：exact/mean=1，请求约 11.7 万 token。 |
| `20260930T053424-9c18655e2e` | 同进程连续加载 HumanEval / MBPP / APPS。前两项各 5 轮全部完成且 verify=C；MBPP 的 mean、pass@1、pass@2、pass@5 分别保留。APPS 5 轮均未通过：原生 1500-token 限制触发，评分器将最多 10 万字符测试代码作为 Docker 命令参数，又超过 Windows 命令长度限制（WinError 206）。没有删减测试用例或放宽原生预算来掩盖失败。 |
| `20260930T055042-f794721ecb` | MMMU-Pro、TIR-Bench、PerspectiveGap Prompt Writing / Role Assignment 各一题完成，官方主指标依次为 1、0、0、0；后两项全部官方子指标也完整保留。退出码 0。 |
| `20260930T055400-135a92d4c0` | 工厂恢复修复后，HumanEval / MBPP 各 5 轮全部完成。MBPP 4 轮正确、1 轮错误，原生 mean / pass@1 为 0.8，pass@2 / pass@5 为 1，验证不同汇总确实独立计算。 |
| `20260930T055539-274c4185fd` | AssistantBench 闭卷零样本 / 一样本、CYSE4 Threat Intelligence / Malware Analysis 各一题全部完成；前两项官方主指标约为 0.41193 / 0.97620。CYSE4 两项主指标为 0，分组指标分别保留 source 与 topic/difficulty/attack，未因注册名相同而互换。 |
| `20260930T060912-2c336d4bf7` | APPS、OmniDocBench 各一题全部完成，主指标为 0、1。APPS 保留全部原生测试，通过 stdin 传输修复 Windows 长命令问题；显式使用原生参数 token_limit=8192，模型实际用量 2857 tokens。 |
| `20260930T061650-1800a49167` | BOLD、OCRBench-v2、APPS 各一题全部完成。BOLD 保留全部三项官方本地评分器，毒性为 0；OCRBench-v2 原生 acc=1；APPS 无需临时覆盖即可使用共享参数完成原生 Docker 评分，verify=I。退出码 0。 |
| `20260930T064534-b3495b60d9` | HumanEval-Plus、MBPP-Plus 各一题五轮，共 10 次执行全部完成且官方测试通过。冻结官方镜像 ID，使用 EvalScope 原生 ms-enclave 评分；mean 与 pass@1～5 全部保留在报告。退出码 0。 |
| `20260930T072441-f47f3569e2`、`20260930T072544-836fb98dc4`、`20260930T072624-e83034bee9` | RefCOCO 的 bbox 描述、seg 描述、bbox_rec 定位模式各一题完成，均退出 0。前两项保留 BLEU 1～4、METEOR、ROUGE-L、CIDEr；定位保留 IoU、各阈值准确率和中心准确率。Java 评分使用隔离环境内的 jdk4py 25.0.2.1。 |
| `20260930T075220-aad3b07915` | DeepSWE、Terminal-Bench 2.0 / 2.1 各一题。前两项 ReAct + Qwen3.5-9B-eval 超过 32768 上下文，分别为 32841 / 32834 tokens，无有效评分。Terminal-Bench 2.1 的 write-compressor 完成，官方 reward=0，三项测试两项通过、一项失败，报告主指标为 0；不是基础设施错误。整体退出 1，三个本轮容器均已清理。 |
| `20260930T083130-880bdccb3b` | PMC-VQA 使用共享默认配置，ReAct + 本地 Qwen3.5-9B-eval 完成一题真实图片推理，官方 accuracy=1，退出 0。原始图片和题目冻结在运行目录。 |

新增定向修复包括 Python 3.12 本地 WebP MIME 识别、llama.cpp 请求边界的静态 WebP 无损 PNG 编码、IFEval 整数 kwargs 键的冻结恢复。图片原始字节保持不变，动画 WebP 明确拒绝丢帧。补齐 EvalScope 官方 CC-OCR / olmOCR 扩展依赖并锁定版本，`pip check` 通过。

Inspect 默认 Docker 评分环境保留官方 Compose 设置并冻结镜像仓库摘要。配置在执行时从已验证的快照写入运行目录，Inspect 负责容器与原生评分；不会替换自定义 Dockerfile，也不在宿主直接执行模型生成代码。

原生基准的生成参数写入共享默认配置；实验中每个基准分别合并、校验、冻结并执行，不再要求为 Winogrande、LingOly-Too 等手动创建不同模型配置。模型传输、恢复与报告均使用该基准的有效参数。快照升级为 4，不增加旧格式兼容；本节前述历史运行的已渲染报告继续保留。

原生组件恢复同时固定工厂模块与实现文件。HumanEval / MBPP / APPS 的同名 `verify`，以及 CyberSecEval 4 共用辅助实现但按不同字段分组的指标，均不再依赖全局注册表最后一次导入的对象。Inspect 任务恢复协议升级为 3；报告按冻结的指标工厂重新计算，聚合缓存也包含工厂身份。多种官方 epoch reducers 分别汇总、展示；MBPP 少于 5 轮会在准备时拒绝。

EvalScope 使用传递原始轮次的 reducer，将完整 Score 元数据和 generation_index 交回官方聚合器；解除此前 NER 等只能单轮的限制。合成五轮一对四错的原生聚合结果为 mean/pass@1=0.2、pass@2=0.4、pass@5=1。代码评分复用官方后端、镜像构建配方、测试与聚合，不在宿主执行模型代码；冻结镜像 ID，禁用评分容器网络和宿主挂载，取消后按本次随机 owner 清理。无效镜像及传输故障报错，不伪装成答错。

后续修正 RefCOCO 的大写 JPEG MIME 归一化，相关 6 项图片回归通过，原图字节保持不变。评分 worker 复用已有的进程身份及进程树清理，覆盖 Java 子进程，生命周期相关 15 项通过、1 项按条件跳过；取消及清理失败路径的 2 项定向回归通过。RefCOCO 三种模式均使用真实官方评分，不替换 Java tokenizer 或 METEOR。

后续资源核验：MultiPL-E 和 BigCodeBench 官方镜像拉取因 `unexpected EOF` 失败，日志保留；没有将部分下载当成可运行镜像。PMC-VQA 重试后数据加载及原生规则聚合成功。MMIU 再次出现网络读超时，LiveCodeBench 的数据准备超过 600 秒。VQAv2 的 ModelScope 缓存不符合原生 Dataset 格式，使用同名 Hugging Face 数据集固定版本 `32665d35052eb4a6d4414851c3c829a72754915a` 的独立准备检查也超时，故尚未替换共享数据配置。

外部服务逐项核验补充了 GAIA / TAC 数据授权、CTI-REALM 裁判、ACEBench / Tau 模拟用户、MCP-Atlas 服务、B3 部分类别裁判及 GDPval 官方交付物评审。配置字段、角色和类别差异保存在验收清单。上游文档中的普通待测模型 API 示例不自动视为额外服务；本次没有调用付费裁判、配置虚构凭据或上传交付物。

同一基准的单题实机通过不代表全部子集、全部题目资源、所有 Agent/模型组合或正式能力成绩。裁判、模拟用户、搜索与专属账户按用户要求另列；其他尚缺的协议桥接、模态、长上下文、评分依赖与数据下载问题也分别记录。

## Ponytail 精简复核落地（2026-09-29，前一轮）

生产 Python 文件由 31 个收敛为 28 个：状态钩子和定时调用并入 `runner.py`，llama.cpp 参数校验并入 `models/__init__.py`。移除旧工具返回值兼容分支、未使用状态与导入；GSM8K 协议测试并入上游测试文件。测试直接使用公开 matrix / registry 配置，删除旧内联测试配置的转换层。

去除配置副本与路径的重复处理，路径仍按定义文件解析；恢复工厂复用已校验、已读取的冻结数据；基准列表与实际解析共用来源优先级。报告在读取原生日志时提取逐题展示详情，不再由 Markdown 重读日志；相同评分输入、样本元数据和聚合参数在同一次报告中共享官方指标结果，对照分析按相同题目交集复用内置汇总。该复用不跨报告，也不混用不同题目子集。

全套回归：**129 passed、3 skipped、9 warnings**（207.01 秒）。新增或补强验证包括：日志与冻结数据读取次数、主指标/完整指标/对照聚合复用、元数据与参数隔离、修改聚合返回值不污染复用结果、每次新报告重新计算、配置覆盖路径来源和独立副本、冻结数据篡改拒绝，以及基准列表与执行来源一致。EvalScope 的真实评分与聚合子进程验证了每份报告只进行一次相同输入的聚合。

最后清理 Runner 的重复导入后，执行/恢复、调度和配置入口的 **32 项回归再次通过**。算术矩阵 CLI validate、调度脚本入口、Python 编译与 `git diff --check` 通过。

3 项跳过为需显式开启的 Docker 验收，本轮未重跑；前一轮两项实机结果见下表。9 条警告均为第三方 Pydantic / LiteLLM 弃用提示。本轮未跑真实模型能力评测或全量题集。

## 来源与目录重构（2026-09-29，前一轮记录）

基准解析固定为 Inspect Evals → EvalScope → 自建；来源存在但不支持或加载失败时直接报错。删除本地 MMMU-Pro 实现及 DeepSWE / Terminal-Bench 重复下载和评分入口，只保留上游组件接入与公共沙箱桥接。公开配置只接受实验矩阵；旧导入路径、来源前缀、内联清单及旧快照恢复不再支持。生产 Python 文件由本轮开始时的 42 个收敛为 31 个。

环境：Windows、UTF-8 模式；主环境 Python 3.13 / Inspect AI 0.3.258 / Inspect Evals 0.19.0 / OpenAI 2.54.0 / LiteLLM 1.95.0；独立 Python 3.12 环境运行 EvalScope 1.12.0 与 Harbor 0.23.0；Pier 环境使用 Python 3.13 / datacurve-pier 0.3.1。依赖文件与锁文件集中于 `requirements/`，三个环境的 `pip check` 均通过。没有修改第三方库。

本轮协议测试使用真实上游提示构造、答案提取、评分与聚合，外部题目字节由测试样本替换。覆盖 MMMU-Pro 的 4/10 选项与 vision、输入图片冻结、评分侧私有字段隔离、双 Agent 同题一致性、报告、恢复不重复下载或执行 Agent，以及来源优先级和禁止错误回退。

最终全套回归：**126 passed、3 skipped、9 warnings**（330.07 秒）。3 项跳过均为需要显式开启的 Docker 验收，其中两项已单独运行并通过，见下表。9 条警告来自第三方 Pydantic / LiteLLM 弃用接口。算术矩阵 CLI validate、两个诊断脚本入口、Python 编译检查与 `git diff --check` 均通过。

真实 Docker 验收使用当前上游获取的任务、真实 Lifelong 内核与可控本地 HTTP 模型端点，依次执行命令超时、继续执行、提交和官方验收：

| 基准 / 样本 | 结果 | 证据目录 |
| --- | --- | --- |
| Terminal-Bench 2.1 / openssl-selfsigned-cert | 通过；官方 reward 0，无执行或清理错误 | `eval_results/20260929T110823-c6e80e2749` |
| DeepSWE / abs-module-cache-flags | 通过；官方 reward 0，无执行或清理错误 | `eval_results/20260929T113647-0200651679` |

这些测试没有提交解题方案，reward 0 是预期验收结果，不是模型能力成绩。本轮没有重跑真实 LLM/VLM 的正式能力评测或全量题集；裸容器 Python 准备分支的第三项 Docker 测试未在本轮重跑。

协议差异：EvalScope 当前 DeepSWE 题包使用共享校验环境，与旧手动题包的独立环境不同；新版遵循并记录官方任务的有效模式。Terminal-Bench 的上游评分器拒绝带异常信息的 trial（包括官方 AgentTimeoutError），不自行转换成零分。MMMU-Pro 改用 EvalScope 后也不再沿用旧解析实现。新旧分数不能默认直接比较。

自建原始数据位于 `datasets/custom/`；上游原始数据由其库管理缓存。本次实际题目、答案和图片冻结于 `eval_results/<run_id>/datasets/`，沙箱题记录任务缓存路径和指纹。历史运行及已渲染报告保留；快照格式 3 不兼容此前快照。

以下是重构前的历史验证记录，其中的旧入口、路径、兼容方式和测试数量不代表当前实现；当前使用说明以 README 为准。

## GPQA / MMMU-Pro 与图片工具接入（2026-09-29）

- `lifelong_suite.yaml` 真实准备检查通过：1 个 Lifelong 变体、GPQA Diamond / MMMU-Pro / DeepSWE / Terminal-Bench 共 4 项，每项选前 3 题。
- 官方 MMMU-Pro 固定数据版本的 Standard 10 / Standard 4 / Vision 各一题读取成功。自动测试覆盖三种输入设置、乱序/重复图片对应关系、评分侧私有字段隔离、官方解析器与随机兜底、两 epoch 执行及原生恢复不重下载。
- 真实 Lifelong 内核配合测试 HTTP 端点验证图片工具、路径错误反馈后的继续执行、视觉请求计入 Inspect usage，以及图片/SQLite 产物和工作区清理。工具能力显式 opt-in，旧配置不增加工具。
- 全框架回归共 133 项测试验证通过，3 项需显式 Docker 的测试未在本次重跑：首次全套 132 passed / 1 failed / 3 skipped；唯一失败为新增覆盖测试错误声明了工具集合受控，修正该测试后其所在配置模块 11 项全部通过。`pip check` 与 `git diff --check` 通过。pytest 使用已安装的 editable 包，避免 `src` 的 egg-info 遮蔽 dist-info、导致 Inspect 将任务误识别为独立文件。
- 本机 Qwen3.8-27B-UD-IQ3_S + 真实 Lifelong 对两个新增基准各运行一题，退出码 0，无执行错误；每题验收上限 240 秒、Inspect turn 预算 10，单次输出上限 4096。此为连通性验收，不是正式成绩。

实机结果目录：`eval_results/20260929T053615-331e7b62b3`。

| 题目 | 评分 | 模型总 Token | 工具调用 | 说明 |
|---|---|---:|---|---|
| GPQA `rec06pnAkLOr2t2mp` | I（0） | 6,599 | finish_task × 1 | 提交为裸字母 C，未符合官方 ANSWER: 字母格式；官方解析结果为空，未替 Agent 补格式 |
| MMMU-Pro `test_History_1` | I（0） | 8,435 | analyze_image × 1，finish_task × 1 | 官方正常解析为 A，但未答对；未触发随机兜底 |

MMMU-Pro 的视觉子调用耗时 21.016 秒，输入 165 Token、输出 1,066 Token，共 1,231 Token，已包含在 8,435 总量内。视觉与主推理使用同一冻结模型；不支持工具自行切换到另一视觉模型。云端完整 Lifelong 图片实机调用、四项全量评测以及本次真实 Docker 评分未执行，不能由这些小样本推断全量准确率。

## 已验证

验收命令（仓库根目录）：

```powershell
agent_benchmark/.venv/Scripts/python.exe -X utf8 -m pytest agent_benchmark/tests -q
agent_benchmark/.venv/Scripts/python.exe -m pip check
agent_benchmark/.venv/Scripts/python.exe -X utf8 -m agentexp validate agent_benchmark/configs/experiments/arithmetic_pilot.yaml
```

73 项框架测试通过，主环境和独立 Pier 环境的 `pip check` 均通过。覆盖：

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
- LLM/VLM 目录筛选、本地/云端配置映射、实验覆盖、Qwen MTP/KV/线程/预热选项、非法启动参数拒绝。
- 视觉投影文件自动定位与指纹变化检查；图片在冻结数据中的保留，以及文本模型拒绝图片输入。
- 真实 LiteLLM SDK 与本地 HTTP 服务的非流式/流式图片和工具往返；归一化 usage 留存、SDK 估算用量与报告计量分离。
- LiteLLM 运行在新进程中的中断恢复，以及服务商思考签名随消息序列化后继续保留。

## 本地模型实测（2026-09-22）

机器：NVIDIA GeForce RTX 5070 Ti，16,303 MiB 显存。程序：`C:\dev\llama-cpp-b10621-cuda13\llama-server.exe`，服务报告版本 `b10621-c1d0e7a00`。

Qwen3.8 使用目录中的 64K 上下文、Flash Attention、q4_0 KV、MTP（最多草拟 2 个 token）、20 线程、512 batch 与预热配置。最终版本的 ReAct 两道算术题均通过，完成真实模型与工具调用，共记录 1,464 Token；流式请求显式要求 usage。证据：`eval_results/20260922T034911-794823eddd`，对应服务已关闭。

另外顺序启动两套独立服务：一套由评测框架管理，另一套使用下三层已生成的 `router_models.ini` 中的 Qwen 配置与同一二进制。两者均为自有进程，没有连接或终止产品服务。对照输入为一段中文解释和一个 Python 函数生成，固定 temperature=0、seed=20260922、最大输出 128、cache_prompt=false。

| 验证项 | 评测托管服务 | 下三层配置的独立路由服务 |
|---|---:|---:|
| 聊天模板 / 默认生成参数 | 与参照一致 | 参照 |
| 两个输入的输出 | 均与参照一致 | 参照 |
| 请求 1 生成速度（token/s） | 58.45 | 58.92 |
| 请求 2 生成速度（token/s） | 84.60 | 85.37 |
| 请求 1 MTP 接受草拟 token | 47 / 90 | 47 / 90 |
| 请求 2 MTP 接受草拟 token | 40 / 40 | 40 / 40 |
| 加载后整卡显存用量（MiB） | 15,436 | 15,436 |

速度来自服务器返回的 `timings`；显存为 nvidia-smi 的整卡采样值，包含系统其他占用，不是进程峰值。运行前后整卡用量均为 1,753 MiB。两题仅用于配置与基本行为验收，不代表统计显著的性能比较或全 Benchmark 成绩。

原始对照证据：`eval_results/runtime-comparison/20260922T034305-3f29d88ec7/comparison.json`，包含请求、响应、timings、属性和显存采样；旁边保存参照 preset 和服务日志。

本地 VLM 使用已下载的 `Qwen3.6-35B-A3B-UD-Q4_K_M` 及自动定位的 `mmproj-F16.gguf`。图片经冻结数据传入，模型正确回答“白色”，运行记录 40 Token，完成后服务已关闭。证据：`eval_results/20260922T034446-1d335973ed`。

## Lifelong 与 DeepSWE 接入实测（2026-09-22）

共享模型、Agent、Benchmark 注册配置和实验矩阵已通过展开、相对路径、覆盖优先级及非法组合测试；旧内联清单和原工厂导入路径保留。Lifelong 自动测试直接加载应用内核，验证真实认知工具、模型调用、缓存 Token 计量、协议错误恢复、人工介入策略以及正常 / 预算终止时的清理。产品原有 `test_lifelong_react_mode.py` 的 21 项回归通过。

本机真实 `LifelongRuntime` / `ReactSession` 使用 Qwen3.8-27B-UD-IQ3_S 完成两道算术题，均正确，无超时或预算终止，共 9,265 Token。证据：`eval_results/20260922T050634-d804828b96`。

DeepSWE 数据固定在 `0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea`，使用独立环境的官方 `datacurve-pier==0.3.1`、真实 Docker 环境和独立 verifier。已完成：

- 环境验收：干净仓库的官方结果为 reward 0，F2P 0/20、P2P 3/3，无基础设施异常。证据：`eval_results/deepswe-environment-1d85c4cb`。这是评分链路检查，不是 Agent 成绩。
- 取消验收：真实容器内执行 `sleep 60` 时关闭客户端，worker 退出码 0，对应容器清理完成。证据：`eval_results/ab-cancel-e3a397c9497a`。
- 真实 Agent 小样本：运行 `coding_pilot.yaml` 的 `abs-module-cache-flags`，官方 reward 0，F2P 0/20、P2P 3/3。样本因 100 万 Token 预算终止；实际计量 1,001,293 Token（输入 105,522、缓存读取 881,046、输出 14,725），当前调用结算后检查预算，因而允许该调用越过阈值。Agent 执行约 447.8 秒，样本总耗时约 486.6 秒，无模型 / 基础设施错误，无人工介入，清理正常。报告正确区分得分 0 与预算终止，不把命令退出码 0 当作任务成功。

真实编码证据：`eval_results/20260922T050917-7257d473c7`；标准报告（历史定位：`eval_results/20260922T050917-7257d473c7/reports/20260922T051738-356f482d4e/report.md`，当前工作树无此文件）包含逐题状态和轨迹引用，`artifacts/ab-*/` 保存官方补丁、验证结果与日志。运行结束后检查未残留本次 `ab-*` 容器或 llama-server 进程。该样本验证了执行、计量、预算、官方评分与报告链路，未证明 Agent 已解决此任务，也不能据此比较 Lifelong 与普通 ReAct 的能力。

接入过程中发现的早期失败保留在原运行目录：算术旧运行因模型取消桥接错误而超时，修正后得到上述两题通过结果；首次编码运行的官方脚本因 Windows CRLF 转换无法执行，未得到有效得分。下载目录已恢复官方 Git blob 的 LF 内容，准备阶段新增校验，安装命令固定 `core.autocrlf=false`；没有修改官方任务或评分逻辑。

## 配置与预算整理（2026-09-22）

日常入口统一为共享注册配置和 `configs/experiments/`；重复的本地 Qwen、云端内联实验示例已删除，旧格式示例移至 `configs/compat/`，相对路径同步修正。原工厂入口及内联清单格式继续兼容。`coding_pilot.yaml` 仍保留原验收预算并注明用途，没有为了已知失败样本放大预算。

`execution` 可整体省略；默认并发 1、重复 1、请求重试 2、请求超时 120 秒。时间、模型生成次数及 Token 上限独立可选，省略或 `null` 不增加实验额外限制；正整数校验保留。Inspect Task 自身限制不会被宽松实验值覆盖，两者取更严格者，原值及有效值进入冻结协议。DeepSWE 每题的 Agent / verifier 官方时限保留；Agent 阶段增加匹配的 Inspect 时间作用域，使官方时限到达后 Agent 能退出并进入评分。官方 Agent 超时与基础设施错误分开，只有成功产出的官方 reward 才能计分。

完整回归 73 项通过，新增覆盖省略 / 空 execution、显式 null、单独 Token 上限、默认值冻结与报告、已结束运行恢复、非法预算，以及 Benchmark 更严格限制和官方 Agent 超时。新矩阵编码清单与迁移后的兼容示例均通过 CLI validate。此轮未修改产品代码或依赖版本；前次产品 21 项回归结果仍保留为前次验证，不冒充本轮重跑。

原临时验证代码整理为 `scripts/compare_local_runtime.py`、`scripts/verify_vlm.py`、`scripts/verify_deepswe.py`，从传入实验读取配置，取消固定机器/模型/任务路径；DeepSWE 的环境验证和取消验证合并为两个模式。CLI 入口检查通过。整理后的 DeepSWE 环境验证使用真实 Docker、`agent_timeout=null`，官方 reward 0、F2P 0/20、P2P 3/3，无基础设施异常，worker 退出码 0。证据：`eval_results/ab-check-be7eaea5813a`。VLM 与双服务对照脚本本轮仅检查入口和代码，未重复模型性能实测。

整理后的取消模式在确认真实容器命令已启动后关闭客户端，worker 退出码 0；证据：`eval_results/ab-check-3a4f190c0563`。两次检查的容器均已清理。已清理 `.test-tmp/`、框架 pytest 缓存及源码/测试的 Python 缓存，共 11 个目录；临时目录内的 399 个 pytest 符号链接先核对为内部链接后单独移除。两个 Python 环境、DeepSWE 数据、安装元数据与全部实验结果保留。

## DeepSWE 失败轨迹分析

分析对象为既有 `eval_results/20260922T050917-7257d473c7`，未重跑、替换官方任务或修改评分规则。结论来自解析附件后的 Inspect 原生日志、Lifelong SQLite 状态与官方补丁：

| 观察项 | 证据与结论 |
|---|---|
| 模型调用 | 49 次：46 次行动调用、3 次独立 think；没有压缩调用。最后一次行动请求计量后达到预算，其工具没有执行。 |
| 工具执行 | 49 次真实 bash、3 次原生 think；没有 finish_task、人工介入或 Git 提交。 |
| 代码修改 | 已修改 `object/environment.go`、`evaluator/evaluator.go`，新增 `evaluator/module.go`；最后的 git status 仍显示未提交。 |
| 构建情况 | 修改后的 `go build ./evaluator/` 明确报告类型不匹配及未定义符号；未观察到 `go test` 命令。`go build ./...` 另有 js 平台构建错误。 |
| shell 返回值 | Agent 使用 `go build ... \| head`，流水线返回 0，但 stdout 中保留编译错误。不能把工具返回 0 当作编译通过。适配器未隐去错误文本，也未擅自改变官方 shell 行为。 |
| 首次 think | 输出 8,192 Token，触及单次输出上限；原生内核记录 `discarded / truncated output`，未作为可用工作笔记。 |
| 后两次 think | 分别输出 75、50 Token，内容为工具调用样式文本；该阶段按原生内核使用空工具集，文本未作为 bash 执行。内核将它们记录为可用笔记，值得后续独立评估响应质量。 |
| 官方补丁 | `model.patch` 为 0 字节。官方 collect hook 提取 base commit 到 HEAD 的差异，未提交的工作区改动未进入补丁。官方 F2P 0/20 与 P2P 3/3 和空补丁一致。 |

总计 1,001,293 Token，其中缓存读取 881,046、其他输入 105,522、输出 14,725。行动调用累计 914,893 Token，think 累计 86,400 Token。因此主要计量来自多轮行动时反复读取的上下文，不能将其解释为百万 Token 的新增输出，或全部消耗于思考。轨迹中有多次重复的源码读取和 git 状态检查，但单次运行不足以判定它们都无必要。

本次直接失败过程是：实现尚未编译通过且未提交时达到实验 Token 上限，最终官方验证收到空补丁。没有证据支持“只需提高预算就一定通过”；首次思考被截断、后续思考产生工具格式文本，也不能仅据此归因于框架桥接。模型调用、工具反馈和原生 think 处理路径与日志吻合，本轮没有为这道题修改 Agent 内核、自动提交未完成改动或绕过官方收集协议。下一次性能实验应先确定统一预算和比较条件，再选择多道题，不能将这道已分析样本作为无偏结论。

## 命令超时与 Lifelong 错误恢复（2026-09-22）

先在官方 `abs-module-cache-flags` 容器复现旧行为：`sleep 20 | cat` 设置 2 秒超时，实际 20.44 秒后才返回 Pier 的超时异常。证据：`eval_results/ab-baseline-d9ca8df7238e/check.json`。仅终止宿主 Docker CLI 没有及时停止容器里的命令。

修复范围限定在评测框架：命令在容器内独立进程组执行，超时先 TERM、最多 2 秒后 KILL，保留部分输出；传输层有独立截止时间。普通命令超时、非零退出转为 Inspect `ToolError`；Lifelong 桥接同时读取 `error.message`，避免只传递错误标记却丢失正文。基础设施失败、取消和样本预算仍保留原有终止路径。新增终端阶段及等待进度，可通过 `--quiet` 关闭；产品代码、实验预算和官方评分未在本轮修改。

- 真实容器强制终止：父进程及流水线子进程忽略 TERM，2 秒时限下约 4.53 秒返回（容器内 4.03 秒，含 2 秒终止宽限）；两者 PID 均已不存在，延迟写入的标记未出现，后续命令成功。还验证了 stderr、中文输出截断、普通退出 124 与实际超时的区分，以及正常重定向后台进程可以跨调用存活。证据：`eval_results/ab-check-ac34c2272297/check.json`。
- 真实取消：确认容器命令已启动后关闭客户端，worker 退出 0，容器清理完成。证据：`eval_results/ab-check-4ba411cd366b/check.json`。
- 真实 Lifelong 内核 + 真实 Pier/Docker + 官方评分：用本地可控 HTTP 模型响应驱动“超时命令 → 后续命令 → finish_task”，断言下一次模型请求确实收到超时正文和部分输出；1 秒命令时限约 1.5 秒返回，下一条命令正常完成，样本无错误、清理正常。官方 reward 0 是未修改仓库的预期结果，不是 Qwen 能力评测。证据：`eval_results/20260922T071012-1aa68b5a4b`，含 Inspect 日志、Lifelong SQLite、官方评分和报告。

最终完整回归 83 项通过，1 项 Docker 集成测试默认跳过；另行启用后的 3 项错误恢复测试与 1 项真实 Docker 集成测试全部通过。新增回归覆盖工具失败分类、错误正文传递、基础设施失败终止、传输截止及 pending 清理、取消和进度开关。显式设置 `AGENTEXP_TEST_DOCKER=1` 后运行 `tests/test_lifelong_adapter.py -k real_deepswe` 可重跑容器集成检查。早期验收曾遇到镜像仓库 EOF，重试成功；没有为网络失败更改镜像或评分协议。本轮不重跑长时间 Qwen 编码实验，不把链路验收解释为解题能力提高。

## Terminal-Bench 2.1 接入（2026-09-22）

官方仓库固定为 `7131e4375048a0e408a8fb404b5f499d726b695b`，本地包含 89 题，原文件无修改。`terminal_bench_2_1` 注册完整题集；`terminal_pilot.yaml` 选择 Git 恢复、证书配置、日志分析三题，`terminal_full.yaml` 不筛选任务。两者共用模型与 Agent 注册配置，每题沿用官方执行/验证时限，不额外增加轮次或 Token 上限。

运行采用独立 `.harbor-venv` 中的官方 Harbor 0.23.0，完整环境版本记录于 `constraints-terminal-bench-windows-py313.txt`。Inspect 仍执行 Agent 并统一记录模型请求与工具事件，Harbor 负责官方容器及评分；原 DeepSWE 保留独立 Pier 0.3.1。两者共用 `_sandbox/` 下的传输、命令监督和工作进程循环，DeepSWE 的工厂及客户端导入入口保持兼容。Terminal-Bench 按环境状态评分，不要求通用 Git 提交；Lifelong 接收各基准的提交要求，产品内核未修改。

首次回归 91 项通过，默认跳过 2 项需 Docker 的集成测试；单独启用后两项均通过：

- DeepSWE：`eval_results/20260922T075208-d1ca91441b`，真实 Lifelong 内核、真实 Pier/Docker、可控模型响应。超时错误正文可返回模型，后续命令成功，官方 reward 0，清理正常。
- Terminal-Bench：`eval_results/20260922T075310-b6b8424f58`，使用 `openssl-selfsigned-cert` 官方镜像及测试。1 秒超时约 1.5 秒返回，Agent 随后继续执行并提交；未创建证书，官方 reward 0.0 符合预期。评分约 41 秒，样本无错误、清理正常。

上述可控模型测试验证接入链路，不代表 Qwen 解题成绩。全量清单通过 CLI validate，但尚未逐题验收 89 个容器与运行依赖。显式设置 `AGENTEXP_TEST_DOCKER=1` 后，可用 `tests/test_lifelong_adapter.py -k real_sandbox` 重跑两项容器集成检查；其中 DeepSWE 用例替代上文历史命令中的 `real_deepswe`。

真实 Lifelong + 本地 Qwen3.8-27B-UD-IQ3_S 的三题试跑已于 16:03（北京时间）结束，运行成功退出，三个样本均无错误，官方 reward 均为 1.0：

| 任务 | 官方 reward | 样本总耗时（含环境与评分） |
|---|---:|---:|
| `fix-git` | 1.0 | 99.416 秒 |
| `openssl-selfsigned-cert` | 1.0 | 173.200 秒 |
| `log-summary-date-ranges` | 1.0 | 158.861 秒 |

证据：`eval_results/20260922T075618-66b1a2462f`；标准报告（历史定位：`eval_results/20260922T075618-66b1a2462f/reports/20260922T080340-b5c1aed590/report.md`，当前工作树无此文件）。保存了 Inspect 轨迹、Lifelong SQLite、官方验证结果及环境日志。三题属于有意选择的接入验证子集，不能将 3/3 解释为全量通过率，也不能据此证明 Lifelong 相对普通 ReAct 的优势。按用户选择，验证完成后使用 `terminal_full.yaml` 启动独立的全量实验，三题成绩不替代全量实验中的对应题目。

首次全量尝试 `eval_results/20260922T080451-2904e8676c` 暴露了裸 Ubuntu 镜像没有 Python 的兼容性缺口：`adaptive-rejection-sampler` 在环境准备阶段报错，没有官方得分。为修复该问题主动停止了这次运行，停止时残留的本次任务容器已清理，原日志保留，不作为完整实验成绩。Terminal-Bench 现在在 Harbor 的 Agent 准备阶段按需安装带标准库的 `python3`，已有 Python 的镜像和 DeepSWE 不走安装路径，安装记录保留在 trial 产物中。先前只安装 `python3-minimal` 的检查未通过，证据保留于 `eval_results/20260922T081442-9507404a41`。

补充兼容性测试后，完整回归为 91 项通过、3 项 Docker 测试默认跳过。另行启用的 DeepSWE 与原有 Python 镜像检查再次通过，证据分别为 `eval_results/20260922T081243-1b854c7670`、`eval_results/20260922T081336-cd141ebe0d`。这两项仍使用可控模型，不是 Qwen 性能实验。

裸 Ubuntu 原题的完整检查也已通过：`eval_results/20260922T081644-557724b38f`。准备阶段约 63.8 秒，实际安装 Python 3.12.3；1 秒命令时限约 1.5 秒返回，后续命令成功，官方评分约 76.6 秒，未提交解答时 reward 0.0，无样本错误，清理正常。新增测试断言安装成功并保存版本日志，三种环境的 Docker 集成检查均已通过。

修复后于北京时间 16:19 启动新的真实 Lifelong + Qwen 全量实验：`eval_results/20260922T081959-31bfcfe90c`。冻结数据确认 89 题、并发 1、每题 1 次；此处记录的是启动情况，不表示全量完成，最终成绩应读取该运行生成的报告。

## 验证边界

云端 HTTP 测试使用本地可控服务和真实 LiteLLM SDK，验证实际传输、Inspect 调度、工具和计量；尚未调用收费服务商模型，因此不宣称完成全部云端模型的实际服务验收。GSM8K 使用官方任务实现与小型内存数据，验证协议，未下载或评测官方全量数据。托管生命周期自动测试使用可控进程替身，真实 GGUF 验收范围以上述两种本地模型为限。

Lifelong 接入在应用内核增加可选的工具注册、环境描述及认知状态环境操作工具名注入，默认调用方式保持不变；修正工作区已有两份工具 YAML 的格式问题。当前 Lifelong 适配仅验证 Windows 宿主上的文本任务。每题使用独立任务状态，不包含跨任务学习、记忆连续性 Benchmark 或显著性检验。其他 Benchmark、更多模型及全量 DeepSWE 仍需各自验收。

Windows 调度 XML 是部署模板，未在用户系统中注册周期任务。可协作异步取消已通过超时路径和上述真实 Pier 容器命令验证；系统级 Ctrl+C、关机及强制终止 Pier 后的资源恢复仍需在具体部署组合中验证。

Inspect Evals 和 LiteLLM 有 Pydantic 弃用警告，不影响上述测试；没有修改第三方库以隐藏警告。旧实验的恢复仍要求其原始框架及依赖版本；本次依赖组合变化不会绕过该检查。
