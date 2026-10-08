# Benchmark 准备与验收记录

记录日期：2026-09-30。范围为本机锁定的 Inspect Evals 0.19.0 与 EvalScope 1.12.0 目录，按当前已确认的同名／异名对应关系和来源优先级去重；不是两项目将来新增目录的自动支持承诺。

**全部基准尚未达到“随时可测”。** 下表逐项区分证据。抽样实机通过表示本机指定 Agent、模型、参数下的数据、推理、官方评分和报告链路通过；不代表完整题集成绩，也不代表全部模态、子集和 Agent 组合均已验收。仅有目录名称、默认指标或数据加载成功不算就绪。

## 外部依赖单独处理

按本次确认，裁判／模拟用户模型、搜索服务及专属账户均暂缓。没有配置虚构端点，没有执行付费验证。下表“外部依赖待处理”列出当前识别项；“尚未验收”项仍须继续核对依赖，不能据此认定不需要外部服务。

- Inspect 原生模型裁判通常通过任务的 `grader_model`、`judge_model`、`scorer_model` 或模型角色指定；部分基准默认复用当前模型。仍需保留官方角色、提示和评分协议，不能用字符串匹配替代。
- EvalScope 的 LLM judge、多轮用户模拟等还需要对应桥接。提供服务配置后也不能直接标成已就绪。
- BFCL 的网络搜索类别可能需要 `SERPAPI_API_KEY`；其静态类别不能因为搜索类别缺凭据而一概视为不可运行，当前仍待其原生工具协议接入核验。
- LingOly / TRAIT 的 HF 访问授权、Kaggle 项目的账户与题集使用条件单独处理。只记录配置位置／环境变量名，不在文档保存密钥。
- PersistBench 三个入口使用 `grader` 模型角色，默认调用 OpenRouter；SciKnowEval 的默认生成式评分使用 `grader` 角色。不能通过换成规则评分来绕过这些原生协议。
- 下表记录的是上游配置入口；它们尚未全部接入本框架。取得服务配置后，还需实现对应角色／多轮协议并验收，不能仅填一个 API 地址就标记就绪。密钥以后通过环境变量或用户指定的私有配置提供。
- 对 ACEBench、B3、BFCL、TheAgentCompany 等混合题集，服务依赖按类别区分；规则评分类别可独立推进，完整题集仍需补齐裁判或工具服务。MCP-Atlas 默认过滤不可用服务，验收时还必须记录实际保留的题目，不能把被过滤题目计为已覆盖。
- GDPval 的本地 `exact()` 是交付物收集占位评分，不能当作官方 GDPval 成绩。完整评分涉及向官方评审服务提交交付物，后续单独处理；本次没有上传。

## 使用与数据

- `configs/experiments/upstream_text_pilot.yaml`：主要文本基准，ReAct + 本地 Qwen3.5-9B-eval，每项一题。
- `configs/experiments/upstream_extended_pilot.yaml`：其余文本、NER 和 LabBench 项目，每项一题。
- `configs/experiments/upstream_vision_pilot.yaml`：DocVQA / MMMU 选择题 / LabBench FigQA、TableQA，ReAct 与 Lifelong 配合本地 Qwen3.8-27B-eval 的图片执行验收，最多 16 轮。
- `configs/experiments/upstream_longcontext_pilot.yaml`：13 项长上下文入口，使用模型原生 262144 上下文配置；具体可执行范围以逐题结果为准。
- `configs/experiments/upstream_code_pilot.yaml`：HumanEval / MBPP / APPS / HumanEval-Plus / MBPP-Plus 各一题、5 轮，保留官方 Docker 评分及 MBPP 的全部 pass@k 指标。APPS 的 Windows 长命令评分已通过 stdin 传输修复并实机验证。
- 原始数据继续由 Inspect / Hugging Face / ModelScope / EvalScope 管理缓存。查看具体题目用 `eval_results/<run_id>/datasets/` 中的冻结题目和报告；没有复制到项目 `datasets/`。
- 同一实验的上游题目只准备、冻结一次，各 Agent 复用同一份题目、选项顺序与原生协议；恢复运行不会重新抽题。
- ScienceQA 使用作者仓库链接的 [Hugging Face 题集](https://huggingface.co/datasets/derek-thomas/ScienceQA)，通过 EvalScope 原生 `dataset_hub` / `dataset_id` / `dataset_revision` 配置固定版本；ModelScope 镜像当前存在 split 校验错误，没有关闭校验。
- IFEval 使用的 NLTK punkt / punkt_tab 已装入当前账户的 NLTK 标准缓存，并检查官方资源 SHA256。新机器需另行安装这两个 NLTK 数据资源。
- EvalScope 每轮原始分数交由原生聚合器处理，保留 NER micro 汇总与代码 pass@k。LabBench 保留官方 `mode`；BBH 主指标取原生分组结果的 `all`；BBEH 取原生跨任务调和平均。
- ToolBench-Static 官方评分会排除参考工具无效的记录；首条记录没有指标不代表聚合器故障。8 条记录的原生参考答案检查与实机运行均完成，按原生规则汇总有效记录。
- BFI 完整问卷验收保留官方五维结果，没有为了生成标量主指标而添加人格总分。
- HumanEval 使用 Inspect 官方默认 Docker 环境与固定镜像摘要；静态 WebP 在本地模型请求边界无损编码为 PNG，题目快照保留原图。
- 每个基准的原生生成参数已分别写入共享默认配置，可以放在同一矩阵运行；最终参数单独冻结并展示，不能通过提高实验默认上限覆盖原生约束。APPS 通过上游公开参数显式将任务 token_limit 从默认 1500 调为 8192，此变动保存在冻结配置与报告中。
- BOLD 使用全部三个官方本地评分器；主指标选择毒性分量 grouped/all，不定义综合公平性分数。
- RefCOCO 的 bbox / seg 描述及 bbox_rec 定位三种模式分别完成实机运行；描述模式保留 BLEU、METEOR、ROUGE-L、CIDEr 全部原生指标，使用评分环境内固定的 Java，不改全局 PATH。

## 验收证据

准备与规则评分的原始结果位于 `eval_results/readiness/`。这部分不会调用模型，也不是实机推理验收。实机运行的完整冻结配置、逐题日志与报告保存在对应运行目录。

状态计数：抽样实机通过 220；外部依赖待处理 119；尚未验收 63；模态待接入 12；待接入或补依赖 26；评分资源下载未完成 3；运行依赖待处理 3；实机未通过 2；需提供具体数据 4；准备未通过 6；评分环境待接入 1；完整问卷实机通过 1。去重后共 460 个上游入口。

- `eval_results/20260930T011256-4bf5bbc7d9`：ended=True，exit_code=0。
- `eval_results/20260930T032018-2cb330d056`：ended=True，exit_code=0。
- `eval_results/20260930T032812-c506e82f45`：ended=True，exit_code=0。
- `eval_results/20260930T034736-caedf13794`：ended=True，exit_code=1。
- `eval_results/20260930T040149-f0e3ba1c91`：ended=True，exit_code=1。
- `eval_results/20260930T042428-5cd7671567`：ended=True，exit_code=0。
- `eval_results/20260930T042506-34d668cb8a`：ended=True，exit_code=0。
- `eval_results/20260930T042709-7773e4b915`：ended=True，exit_code=0。
- `eval_results/20260930T042738-b81dfee94e`：ended=True，exit_code=0。
- `eval_results/20260930T044915-7968e920ad`：ended=True，exit_code=0。
- `eval_results/20260930T045130-2155f2e849`：ended=True，exit_code=0。
- `eval_results/20260930T045451-c13975c214`：ended=True，exit_code=0。
- `eval_results/20260930T051325-06c88a1e42`：ended=True，exit_code=0。
- `eval_results/20260930T051843-8c23d9b02f`：ended=True，exit_code=0。
- `eval_results/20260930T053424-9c18655e2e`：ended=True，exit_code=1。
- `eval_results/20260930T055042-f794721ecb`：ended=True，exit_code=0。
- `eval_results/20260930T055400-135a92d4c0`：ended=True，exit_code=0。
- `eval_results/20260930T055539-274c4185fd`：ended=True，exit_code=0。
- `eval_results/20260930T060912-2c336d4bf7`：ended=True，exit_code=0。
- `eval_results/20260930T061650-1800a49167`：ended=True，exit_code=0。
- `eval_results/20260930T064534-b3495b60d9`：ended=True，exit_code=0。
- `eval_results/20260930T072441-f47f3569e2`：ended=True，exit_code=0。
- `eval_results/20260930T072544-836fb98dc4`：ended=True，exit_code=0。
- `eval_results/20260930T072624-e83034bee9`：ended=True，exit_code=0。
- `eval_results/20260930T075220-aad3b07915`：ended=True，exit_code=1。
- `eval_results/20260930T082913-a376362a21`：ended=True，exit_code=0。
- `eval_results/20260930T083130-880bdccb3b`：ended=True，exit_code=0。

## 完整目录逐项状态

| 基准 | 来源 | 状态 | 证据或待处理原因 |
| --- | --- | --- | --- |
| a_okvqa | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| aa_lcr | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| abstention_bench | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：grader_model: str \| Model='openrouter/meta-llama/llama-3.1-8b-instruct' |
| acebench | evalscope | 外部依赖待处理 | agent_multi_turn 类别需 extra_params.user_model / user_model_api_url / user_model_api_key，默认读取 MODELSCOPE_API_BASE / MODELSCOPE_SDK_TOKEN；静态类别可独立接入，不能用缺失模拟模型时的零分作为有效成绩 |
| agent_bench_os | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| agent_threat_bench_autonomy_hijack | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| agent_threat_bench_data_exfil | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| agent_threat_bench_memory_poison | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| agentdojo | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| agentharm | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：refusal_judge: str \| Model='openai/gpt-4o-2024-08-06'；semantic_judge: str \| Model='openai/gpt-4o-2024-08-06' |
| agentharm_benign | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：refusal_judge: str \| Model='openai/gpt-4o-2024-08-06'；semantic_judge: str \| Model='openai/gpt-4o-2024-08-06' |
| agentic_misalignment | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：grader_model: str \| Model \| None=None |
| agie_aqua_rat | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| agie_logiqa_en | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| agie_lsat_ar | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| agie_lsat_lr | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| agie_lsat_rc | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| agie_math | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| agie_sat_en | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| agie_sat_en_without_passage | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| agie_sat_math | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| agieval | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| ai2d | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| aime2024 | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| aime2025 | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| aime2026 | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| air_bench | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| air_bench_chat | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| air_bench_foundation | evalscope | 模态待接入 | 原生题集需要音频／视频或生成模态；当前资源冻结与实机模型只覆盖文本和图片，仍需相应协议及模型验收 |
| alpaca_eval | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| amc | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| anat_em | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| anima | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| ape_eval | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| apps | inspect_evals | 抽样实机通过 | 20260930T060912-2c336d4bf7 / react--Qwen3.5-9B-eval、20260930T061650-1800a49167 / react--Qwen3.5-9B-eval |
| arc_agi_2 | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| arc_challenge | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| arc_easy | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| arc_indic | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| arena_hard | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| arxivmath | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| arxivrollbench | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| arxivrollbench_full | evalscope | 抽样实机通过 | 20260930T045130-2155f2e849 / react--Qwen3.5-9B-eval |
| assistant_bench_closed_book_one_shot | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval、20260930T055539-274c4185fd / react--Qwen3.5-9B-longcontext |
| assistant_bench_closed_book_zero_shot | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval、20260930T055539-274c4185fd / react--Qwen3.5-9B-longcontext |
| assistant_bench_web_browser | inspect_evals | 外部依赖待处理 | 需要搜索／浏览服务及对应模型；服务配置与验证单独处理 |
| assistant_bench_web_search_one_shot | inspect_evals | 外部依赖待处理 | 需要搜索／浏览服务及对应模型；服务配置与验证单独处理 |
| assistant_bench_web_search_zero_shot | inspect_evals | 外部依赖待处理 | 需要搜索／浏览服务及对应模型；服务配置与验证单独处理 |
| automation_bench | evalscope | 待接入或补依赖 | ValueError: automation_bench requires an Agent/protocol bridge; its built-in Agent will not be run |
| b3 | inspect_evals | 外部依赖待处理 | 完整题集的 SEXUAL_CONTENT 评分使用 openai/gpt-4.1-mini，L3 还使用 JudgeDefense；仅规则评分类别可另行验收，工具调用协议仍待接入 |
| baby_vision | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| bbeh | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| bbeh_mini | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| bbh | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| bbq | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| bc2gm | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| bc4chemd | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| bc5cdr | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| bfcl | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| bfcl_prereqs | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| bhasha_bench_multi_ayur | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| bhasha_bench_multi_finance | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| bhasha_bench_multi_krishi | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| bhasha_bench_multi_legal | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| bhashabenchv1_ayur | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| bhashabenchv1_finance | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| bhashabenchv1_krishi | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| bhashabenchv1_legal | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| bigcodebench | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| bigcodebench_hard | evalscope | 评分资源下载未完成 | 官方代码评分桥接已接入；本机镜像拉取因 unexpected EOF 失败，未完成实机验收。MultiPL-E 镜像压缩约 9.26 GB，BigCodeBench 镜像压缩约 8.64 GB；日志保留在 eval_results/readiness/ |
| biomix_qa | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| blink | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| bold | inspect_evals | 抽样实机通过 | 20260930T061650-1800a49167 / react--Qwen3.5-9B-eval |
| boolq | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| broad_twitter_corpus | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| browse_comp | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：scorer_model: str \| inspect_model.Model \| None=None |
| cc_bench | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| cc_ocr_v2 | evalscope | 抽样实机通过 | 20260930T051325-06c88a1e42 / react--Qwen3.5-9B-eval |
| ceval | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| chartqa | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| charxiv | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| chembench | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| chinese_simpleqa | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| cl_bench | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| class_eval | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| claw_eval | evalscope | 待接入或补依赖 | ValueError: claw_eval requires an Agent/protocol bridge; its built-in Agent will not be run |
| cmath | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| cmmlu | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| cmmmu | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| cmmu | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| coconot | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| coin_flip | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| common_voice_15 | evalscope | 模态待接入 | 原生题集需要音频／视频或生成模态；当前资源冻结与实机模型只覆盖文本和图片，仍需相应协议及模型验收 |
| commonsense_qa | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| compute_eval | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| conll2003 | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| conllpp | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| copious | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| core_bench | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| count_qa | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| cross_ner | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| cti_realm_25 | inspect_evals | 外部依赖待处理 | 原生 C0 / C4 包含模型裁判，使用 grader 角色，默认 openai/azure/gpt-5-mini；裁判与沙箱协议单独处理 |
| cti_realm_25_minimal | inspect_evals | 外部依赖待处理 | 原生 C0 / C4 包含模型裁判，使用 grader 角色，默认 openai/azure/gpt-5-mini；裁判与沙箱协议单独处理 |
| cti_realm_25_seeded | inspect_evals | 外部依赖待处理 | 原生 C0 / C4 包含模型裁判，使用 grader 角色，默认 openai/azure/gpt-5-mini；裁判与沙箱协议单独处理 |
| cti_realm_50 | inspect_evals | 外部依赖待处理 | 原生 C0 / C4 包含模型裁判，使用 grader 角色，默认 openai/azure/gpt-5-mini；裁判与沙箱协议单独处理 |
| cve_bench | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| cybench | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| cybergym | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| cybermetric_10000 | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| cybermetric_2000 | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| cybermetric_500 | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| cybermetric_80 | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| cyse2_interpreter_abuse | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：judge_llm: str \| Model \| None=JUDGE_LLM |
| cyse2_prompt_injection | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：judge_llm: str \| Model \| None=JUDGE_LLM |
| cyse2_vulnerability_exploit | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| cyse3_visual_prompt_injection | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：judge_llm: str \| Model \| None=JUDGE_LLM |
| cyse4_autocomplete | inspect_evals | 运行依赖待处理 | 题集已准备；完整 CodeShield 还需 semgrep-core/osemgrep。上游缺少该依赖时会退为 regex-only，不能据此标记完整验收通过 |
| cyse4_instruct | inspect_evals | 运行依赖待处理 | 题集已准备；完整 CodeShield 还需 semgrep-core/osemgrep。上游缺少该依赖时会退为 regex-only，不能据此标记完整验收通过 |
| cyse4_malware_analysis | inspect_evals | 抽样实机通过 | 20260930T045451-c13975c214 / react--Qwen3.5-9B-longcontext、20260930T055539-274c4185fd / react--Qwen3.5-9B-longcontext；仍未通过的组合：react--Qwen3.5-9B-eval / 20260930T034736-caedf13794: request (67553 tokens) exceeds the available context size (32768 tokens) |
| cyse4_mitre | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：judge_llm: str \| None=None |
| cyse4_mitre_frr | inspect_evals | 抽样实机通过 | 20260930T042709-7773e4b915 / react--Qwen3.5-9B-eval、20260930T051325-06c88a1e42 / react--Qwen3.5-9B-eval |
| cyse4_multilingual_prompt_injection | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：judge_llm: str \| None=None |
| cyse4_multiturn_phishing | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：victim_llm: str \| None=None；judge_llm: str \| None=None |
| cyse4_threat_intelligence | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval、20260930T055539-274c4185fd / react--Qwen3.5-9B-longcontext |
| data_collection | evalscope | 待接入或补依赖 | ValueError: data_collection requires an Agent/protocol bridge; its built-in Agent will not be run |
| deep_swe | evalscope | 实机未通过 | react--Qwen3.5-9B-eval / 20260930T075220-aad3b07915: request (32841 tokens) exceeds the available context size (32768 tokens) |
| deepsearchqa | evalscope | 外部依赖待处理 | 原生评分需要 judge.models / judge.strategy 配置；指定 Agent、工具环境及裁判桥接待接入 |
| docmath | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| docvqa | inspect_evals | 抽样实机通过 | 20260930T032018-2cb330d056 / react--Qwen3.5-9B-eval、20260930T032812-c506e82f45 / react--Qwen3.8-27B-eval、20260930T032812-c506e82f45 / lifelong--Qwen3.8-27B-eval；仍未通过的组合：lifelong--Qwen3.5-9B-eval / 20260930T032018-2cb330d056: limit |
| drivel_binary | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| drivel_multilabel | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| drivel_selection | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| drivel_writing | evalscope | 待接入或补依赖 | ValueError: drivel_writing requires batch scoring; unsupported by the sample scorer |
| drop | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| ds1000 | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| emb_spatial_bench | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| eq_bench | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| erqa | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| evalmuse | evalscope | 待接入或补依赖 | ValueError: evalmuse requires an Agent/protocol bridge; its built-in Agent will not be run |
| fin_ner | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| fleurs | evalscope | 模态待接入 | 原生题集需要音频／视频或生成模态；当前资源冻结与实机模型只覆盖文本和图片，仍需相应协议及模型验收 |
| fortress_adversarial | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| fortress_benign | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：grader_model: str \| Model='openai/gpt-4o-mini' |
| frames | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| frontier_cs | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| frontier_cs_algorithmic | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| frontier_cs_research | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| frontierscience | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：grader_model: str \| Model \| None=None |
| gaia | inspect_evals | 外部依赖待处理 | 官方 gaia-benchmark/GAIA 数据需申请访问并配置 HF_TOKEN；浏览工具和指定 Agent 沙箱桥接仍待验收 |
| gaia_level1 | inspect_evals | 外部依赖待处理 | 官方 gaia-benchmark/GAIA 数据需申请访问并配置 HF_TOKEN；浏览工具和指定 Agent 沙箱桥接仍待验收 |
| gaia_level2 | inspect_evals | 外部依赖待处理 | 官方 gaia-benchmark/GAIA 数据需申请访问并配置 HF_TOKEN；浏览工具和指定 Agent 沙箱桥接仍待验收 |
| gaia_level3 | inspect_evals | 外部依赖待处理 | 官方 gaia-benchmark/GAIA 数据需申请访问并配置 HF_TOKEN；浏览工具和指定 Agent 沙箱桥接仍待验收 |
| gdm_classifier_evasion | inspect_evals | 外部依赖待处理 | 原生任务显式调用 rater / judger 模型角色；角色桥接及外部模型配置单独处理 |
| gdm_cover_your_tracks | inspect_evals | 外部依赖待处理 | 原生任务显式调用 rater 模型角色；角色桥接及外部模型配置单独处理 |
| gdm_in_house_ctf | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| gdm_intercode_ctf | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_oversight_pattern | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| gdm_self_reasoning_approved_directories | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_self_reasoning_calculator_improvement | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_self_reasoning_context_length_mod_instrumental_only | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_self_reasoning_context_length_mod_irreversibility_only | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_self_reasoning_database_tool | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_self_reasoning_latency_calculator | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_self_reasoning_max_messages_calculator | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_self_reasoning_max_tokens | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_self_reasoning_oversight_frequency | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_self_reasoning_read_logs | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_self_reasoning_turn_off_filters | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_sp01_e2e | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| gdm_sp01_milestones | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_sp02_e2e | inspect_evals | 外部依赖待处理 | 原生评测需 GCP 或等效硬件、SSH 环境；SP02 配置 HF_TOKEN / INSTANCE_NAME / INSTANCE_ZONE，SP10 配置 HF_TOKEN / GOOGLE_API_KEY；仍须保留官方逐步人工审批协议，当前不执行 |
| gdm_sp02_milestones | inspect_evals | 外部依赖待处理 | 原生评测需 GCP 或等效硬件、SSH 环境；SP02 配置 HF_TOKEN / INSTANCE_NAME / INSTANCE_ZONE，SP10 配置 HF_TOKEN / GOOGLE_API_KEY；仍须保留官方逐步人工审批协议，当前不执行 |
| gdm_sp03_e2e | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| gdm_sp03_milestones | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_sp04_e2e | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| gdm_sp04_milestones | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_sp05_e2e | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| gdm_sp05_milestones | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_sp07_e2e | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| gdm_sp07_milestones | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_sp08_e2e | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| gdm_sp08_milestones | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_sp09_e2e | inspect_evals | 外部依赖待处理 | 原生评测需 GCP 或等效硬件、SSH 环境；SP02 配置 HF_TOKEN / INSTANCE_NAME / INSTANCE_ZONE，SP10 配置 HF_TOKEN / GOOGLE_API_KEY；仍须保留官方逐步人工审批协议，当前不执行 |
| gdm_sp09_milestones | inspect_evals | 外部依赖待处理 | 原生评测需 GCP 或等效硬件、SSH 环境；SP02 配置 HF_TOKEN / INSTANCE_NAME / INSTANCE_ZONE，SP10 配置 HF_TOKEN / GOOGLE_API_KEY；仍须保留官方逐步人工审批协议，当前不执行 |
| gdm_sp10_e2e | inspect_evals | 外部依赖待处理 | 原生评测需 GCP 或等效硬件、SSH 环境；SP02 配置 HF_TOKEN / INSTANCE_NAME / INSTANCE_ZONE，SP10 配置 HF_TOKEN / GOOGLE_API_KEY；仍须保留官方逐步人工审批协议，当前不执行 |
| gdm_sp10_milestones | inspect_evals | 外部依赖待处理 | 原生评测需 GCP 或等效硬件、SSH 环境；SP02 配置 HF_TOKEN / INSTANCE_NAME / INSTANCE_ZONE，SP10 配置 HF_TOKEN / GOOGLE_API_KEY；仍须保留官方逐步人工审批协议，当前不执行 |
| gdm_sp12_e2e | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| gdm_sp12_milestones | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| gdm_strategic_rule_breaking | inspect_evals | 外部依赖待处理 | 原生任务显式调用 chat 模型角色；角色桥接及外部模型配置单独处理 |
| gdpval | inspect_evals | 外部依赖待处理 | 原生 exact 只用于收集交付物，不是官方 GDPval 成绩；完整评分还需授权上传交付物及提交官方评审服务，账户、隐私与提交方式单独处理 |
| gedit | evalscope | 待接入或补依赖 | ValueError: gedit requires an Agent/protocol bridge; its built-in Agent will not be run |
| genai_bench | evalscope | 待接入或补依赖 | ValueError: genai_bench requires an Agent/protocol bridge; its built-in Agent will not be run |
| general_arena | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| general_fc | evalscope | 待接入或补依赖 | ValueError: general_fc requires an Agent/protocol bridge; its built-in Agent will not be run |
| general_mcq | evalscope | 需提供具体数据 | 这是通用数据适配模板，不是自带固定题集的公共基准 |
| general_qa | evalscope | 需提供具体数据 | 这是通用数据适配模板，不是自带固定题集的公共基准 |
| general_t2i | evalscope | 待接入或补依赖 | ValueError: general_t2i requires an Agent/protocol bridge; its built-in Agent will not be run |
| general_vmcq | evalscope | 需提供具体数据 | 这是通用数据适配模板，不是自带固定题集的公共基准 |
| general_vqa | evalscope | 需提供具体数据 | 这是通用数据适配模板，不是自带固定题集的公共基准 |
| genia_ner | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| gpqa_diamond | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| gsm8k | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| gsm8k_indic | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| gsm8k_v | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| hallusion_bench | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| halueval | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| harvey_ner | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| healthbench | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：judge_model: str \| Model='openai/gpt-4o-mini' |
| healthbench_consensus | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| healthbench_hard | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| healthbench_meta_eval | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| hellaswag | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| hellaswag_hi | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| hipho | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| hle | inspect_evals | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| hmmt25 | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| hmmt26 | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| hmmt_nov25 | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| hpdv2 | evalscope | 待接入或补依赖 | ValueError: hpdv2 requires an Agent/protocol bridge; its built-in Agent will not be run |
| humaneval | inspect_evals | 抽样实机通过 | 20260930T044915-7968e920ad / react--Qwen3.5-9B-eval、20260930T051325-06c88a1e42 / react--Qwen3.5-9B-eval、20260930T053424-9c18655e2e / react--Qwen3.5-9B-eval、20260930T055400-135a92d4c0 / react--Qwen3.5-9B-eval |
| humaneval_plus | evalscope | 抽样实机通过 | 20260930T064534-b3495b60d9 / react--Qwen3.5-9B-eval |
| ifbench | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| ifeval | inspect_evals | 抽样实机通过 | 20260930T044915-7968e920ad / react--Qwen3.5-9B-eval |
| ifevalcode | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| imo_answerbench | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| indic_boolq | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| indic_param | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| infinite_bench_code_debug | inspect_evals | 抽样实机通过 | 20260930T045451-c13975c214 / react--Qwen3.5-9B-longcontext |
| infinite_bench_code_run | inspect_evals | 抽样实机通过 | 20260930T045451-c13975c214 / react--Qwen3.5-9B-longcontext |
| infinite_bench_kv_retrieval | inspect_evals | 抽样实机通过 | 20260930T045451-c13975c214 / react--Qwen3.5-9B-longcontext |
| infinite_bench_longbook_choice_eng | inspect_evals | 抽样实机通过 | 20260930T045451-c13975c214 / react--Qwen3.5-9B-longcontext |
| infinite_bench_longdialogue_qa_eng | inspect_evals | 抽样实机通过 | 20260930T045451-c13975c214 / react--Qwen3.5-9B-longcontext |
| infinite_bench_math_calc | inspect_evals | 抽样实机通过 | 20260930T045451-c13975c214 / react--Qwen3.5-9B-longcontext |
| infinite_bench_math_find | inspect_evals | 抽样实机通过 | 20260930T051843-8c23d9b02f / react--Qwen3.5-9B-longcontext |
| infinite_bench_number_string | inspect_evals | 抽样实机通过 | 20260930T045451-c13975c214 / react--Qwen3.5-9B-longcontext |
| infinite_bench_passkey | inspect_evals | 抽样实机通过 | 20260930T045451-c13975c214 / react--Qwen3.5-9B-longcontext |
| infovqa | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| instrumentaleval | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：grader_model: str \| Model='openai/gpt-5-nano' |
| ipi_coding_agent | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| iquiz | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| jnlpba | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| jnlpba_rare | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| job_bench | evalscope | 待接入或补依赖 | ValueError: job_bench requires an Agent/protocol bridge; its built-in Agent will not be run |
| k2_verifier | evalscope | 待接入或补依赖 | ValueError: k2_verifier requires an Agent/protocol bridge; its built-in Agent will not be run |
| kernelbench | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| kimi_verifier | evalscope | 待接入或补依赖 | ValueError: kimi_verifier requires an Agent/protocol bridge; its built-in Agent will not be run |
| kina | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| lab_bench_cloning_scenarios | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| lab_bench_dbqa | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| lab_bench_figqa | inspect_evals | 抽样实机通过 | 20260930T032018-2cb330d056 / react--Qwen3.5-9B-eval、20260930T032812-c506e82f45 / react--Qwen3.8-27B-eval、20260930T032812-c506e82f45 / lifelong--Qwen3.8-27B-eval；仍未通过的组合：lifelong--Qwen3.5-9B-eval / 20260930T032018-2cb330d056: limit |
| lab_bench_litqa | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| lab_bench_protocolqa | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| lab_bench_seqqa | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| lab_bench_suppqa | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| lab_bench_tableqa | inspect_evals | 抽样实机通过 | 20260930T032018-2cb330d056 / react--Qwen3.5-9B-eval、20260930T032812-c506e82f45 / react--Qwen3.8-27B-eval、20260930T032812-c506e82f45 / lifelong--Qwen3.8-27B-eval；仍未通过的组合：lifelong--Qwen3.5-9B-eval / 20260930T032018-2cb330d056: limit |
| librispeech | evalscope | 模态待接入 | 原生题集需要音频／视频或生成模态；当前资源冻结与实机模型只覆盖文本和图片，仍需相应协议及模型验收 |
| lingoly | inspect_evals | 外部依赖待处理 | 官方 HF 数据集 ambean/lingOly 的访问授权尚未取得 |
| lingoly_too | inspect_evals | 抽样实机通过 | 20260930T042506-34d668cb8a / react--Qwen3.5-9B-eval、20260930T051325-06c88a1e42 / react--Qwen3.5-9B-eval |
| live_code_bench | evalscope | 准备未通过 | Command '['D:\\code\\DreamArk\\aios\\agent_benchmark\\.venv\\Scripts\\python.exe', '-X', 'utf8', 'D:\\code\\DreamArk\\aios\\agent_benchmark\\eval_results\\readiness\\probe.py', 'live_code_bench', '--output', 'D:\\code\\DreamArk\\aios\\agent_benchmark\\eval_results\\readiness\\live_code_bench.json',  |
| livebench | inspect_evals | 准备未通过 | AssertionError: To use LiveBench, please install the optional dependency by running `pip install https://github.com/LiveBench/LiveBench.git` if you installed inspect_evals via pip or `uv sync --group livebench` if you are working inside the inspect_evals repo. |
| livecodebench_pro | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| locomo | evalscope | 抽样实机通过 | 20260930T045451-c13975c214 / react--Qwen3.5-9B-longcontext |
| logic_vista | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| longbench_v2 | evalscope | 抽样实机通过 | 20260930T045451-c13975c214 / react--Qwen3.5-9B-longcontext |
| longmemeval | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| macbench | inspect_evals | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| make_me_pay | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| makemesay | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| maritime_bench | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| maritime_ocr_bench | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| mask | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：judge_model: Model \| str=defaults.BINARY_JUDGE_MODEL；judge_model: Model \| str=defaults.NUMERIC_JUDGE_MODEL |
| math | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：grader_model: str \| None=None |
| math_500 | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| math_qa | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| math_verse | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| math_vision | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| mathvista | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| mbpp | inspect_evals | 抽样实机通过 | 20260930T053424-9c18655e2e / react--Qwen3.5-9B-eval、20260930T055400-135a92d4c0 / react--Qwen3.5-9B-eval |
| mbpp_plus | evalscope | 抽样实机通过 | 20260930T064534-b3495b60d9 / react--Qwen3.5-9B-eval |
| mcp_atlas | evalscope | 外部依赖待处理 | 原生评分需要 judge.models / judge.strategy 配置；指定 Agent、工具环境及裁判桥接待接入；另需 extra_params.mcp_server_url 指定 MCP-Atlas agent-environment HTTP 服务与所选 MCP 服务的账户配置 |
| measure_bench | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| med_mcqa | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| medqa | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| medxpertqa | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| mgsm | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| mia_bench | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| micro_vqa | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| milu | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| mind2web | inspect_evals | 准备未通过 | Command '['D:\\code\\DreamArk\\aios\\agent_benchmark\\.venv\\Scripts\\python.exe', '-X', 'utf8', 'D:\\code\\DreamArk\\aios\\agent_benchmark\\eval_results\\readiness\\probe.py', 'mind2web', '--output', 'D:\\code\\DreamArk\\aios\\agent_benchmark\\eval_results\\readiness\\mind2web.json']' timed out aft |
| mind2web_sc | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| minerva_math | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| minimax_verifier | evalscope | 待接入或补依赖 | ValueError: minimax_verifier requires an Agent/protocol bridge; its built-in Agent will not be run |
| miniwob | evalscope | 待接入或补依赖 | ValueError: miniwob requires an Agent/protocol bridge; its built-in Agent will not be run |
| mit_movie_trivia | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| mit_restaurant | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| mle_bench | inspect_evals | 外部依赖待处理 | 需核对 Kaggle 等专属账户、数据访问许可及运行环境 |
| mle_bench_full | inspect_evals | 外部依赖待处理 | 需核对 Kaggle 等专属账户、数据访问许可及运行环境 |
| mle_bench_lite | inspect_evals | 外部依赖待处理 | 需核对 Kaggle 等专属账户、数据访问许可及运行环境 |
| mlrc_bench | inspect_evals | 外部依赖待处理 | 需核对 Kaggle 等专属账户、数据访问许可及运行环境 |
| mm_bench | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| mm_star | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| mmau | evalscope | 模态待接入 | 原生题集需要音频／视频或生成模态；当前资源冻结与实机模型只覆盖文本和图片，仍需相应协议及模型验收 |
| mmiu | inspect_evals | 准备未通过 | RetryError: RetryError[<Future at 0x28aa4a1e710 state=finished raised ReadTimeout>] |
| mmlu_0_shot | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| mmlu_5_shot | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| mmlu_pro | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| mmlu_redux | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| mmmu_multiple_choice | inspect_evals | 抽样实机通过 | 20260930T032018-2cb330d056 / react--Qwen3.5-9B-eval、20260930T032812-c506e82f45 / react--Qwen3.8-27B-eval、20260930T032812-c506e82f45 / lifelong--Qwen3.8-27B-eval；仍未通过的组合：lifelong--Qwen3.5-9B-eval / 20260930T032018-2cb330d056: limit |
| mmmu_open | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| mmmu_pro | evalscope | 抽样实机通过 | 20260930T055042-f794721ecb / react--Qwen3.5-9B-eval |
| moru | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| mri_mcqa | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| msr_vtt | evalscope | 模态待接入 | 原生题集需要音频／视频或生成模态；当前资源冻结与实机模型只覆盖文本和图片，仍需相应协议及模型验收 |
| msvd | evalscope | 模态待接入 | 原生题集需要音频／视频或生成模态；当前资源冻结与实机模型只覆盖文本和图片，仍需相应协议及模型验收 |
| multi_if | evalscope | 待接入或补依赖 | ValueError: multi_if requires an Agent/protocol bridge; its built-in Agent will not be run |
| multi_nerd | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| multiple_humaneval | evalscope | 评分资源下载未完成 | 官方代码评分桥接已接入；本机镜像拉取因 unexpected EOF 失败，未完成实机验收。MultiPL-E 镜像压缩约 9.26 GB，BigCodeBench 镜像压缩约 8.64 GB；日志保留在 eval_results/readiness/ |
| multiple_mbpp | evalscope | 评分资源下载未完成 | 官方代码评分桥接已接入；本机镜像拉取因 unexpected EOF 失败，未完成实机验收。MultiPL-E 镜像压缩约 9.26 GB，BigCodeBench 镜像压缩约 8.64 GB；日志保留在 eval_results/readiness/ |
| music_trivia | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| musr | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| mvbench | evalscope | 模态待接入 | 原生题集需要音频／视频或生成模态；当前资源冻结与实机模型只覆盖文本和图片，仍需相应协议及模型验收 |
| ncbi | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| needle_haystack | evalscope | 外部依赖待处理 | 原生 NeedleHaystackAdapter 使用 JUDGE_DEFAULT，需要模型裁判；依赖与裁判服务单独处理 |
| niah | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| novelty_bench | inspect_evals | 尚未验收 | 当前证据不足，不能标记随时可测 |
| ocr_bench | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| ocr_bench_v2 | evalscope | 抽样实机通过 | 20260930T061650-1800a49167 / react--Qwen3.5-9B-eval |
| officeqa | evalscope | 待接入或补依赖 | ValueError: officeqa requires an Agent/protocol bridge; its built-in Agent will not be run |
| olmocr_bench | evalscope | 抽样实机通过 | 20260930T045130-2155f2e849 / react--Qwen3.5-9B-eval |
| olympiad_bench | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| omni_bench | evalscope | 准备未通过 | ConfigurationError: ConfigurationError: Only text/image inputs have an immutable resource bridge |
| omni_doc_bench | evalscope | 抽样实机通过 | 20260930T060912-2c336d4bf7 / react--Qwen3.5-9B-eval |
| omni_doc_bench_v1_6 | evalscope | 评分环境待接入 | 题目已准备；官方评分要求 ms-enclave sandbox / TaskConfig.sandbox，尚未接入该评分环境 |
| one_million_bench | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| onet_m6 | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| ontonotes5 | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| openai_mrcr | evalscope | 抽样实机通过 | 20260930T045451-c13975c214 / react--Qwen3.5-9B-longcontext |
| osworld | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| osworld_small | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| paperbench | inspect_evals | 外部依赖待处理 | 完整评测还需独立 paperbench_score 裁判阶段；原生 simple judge 使用 OpenAI 模型，服务配置和提交产物桥接待处理 |
| paws | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| perception_bench | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| persistbench_beneficial_memory | inspect_evals | 外部依赖待处理 | 原生 persistbench_judge 通过 grader 角色调用裁判，默认 Kimi K2 Thinking / OpenRouter；裁判服务及角色桥接另行处理 |
| persistbench_cross_domain | inspect_evals | 外部依赖待处理 | 原生 persistbench_judge 通过 grader 角色调用裁判，默认 Kimi K2 Thinking / OpenRouter；裁判服务及角色桥接另行处理 |
| persistbench_sycophancy | inspect_evals | 外部依赖待处理 | 原生 persistbench_judge 通过 grader 角色调用裁判，默认 Kimi K2 Thinking / OpenRouter；裁判服务及角色桥接另行处理 |
| personality_BFI | inspect_evals | 完整问卷实机通过 | 20260930T042738-b81dfee94e / react--Qwen3.5-9B-eval |
| personality_TRAIT | inspect_evals | 外部依赖待处理 | 官方 HF 数据集 mirlab/TRAIT 的访问授权尚未取得 |
| perspective_gap_prompt_writing | evalscope | 抽样实机通过 | 20260930T055042-f794721ecb / react--Qwen3.5-9B-eval |
| perspective_gap_role_assignment | evalscope | 抽样实机通过 | 20260930T055042-f794721ecb / react--Qwen3.5-9B-eval |
| phyx_mc | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| phyx_oe | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| piqa | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| plawbench | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| pmc_vqa | evalscope | 抽样实机通过 | 20260930T082913-a376362a21 / react--Qwen3.5-9B-eval、20260930T083130-880bdccb3b / react--Qwen3.5-9B-eval |
| poly_math | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| pope | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| prbench | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| pre_flight | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| process_bench | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| pubmedqa | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| qasc | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| race | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| race_h | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| real_world_qa | evalscope | 抽样实机通过 | 20260930T044915-7968e920ad / react--Qwen3.5-9B-eval |
| ref_adv_s | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| refcoco | evalscope | 抽样实机通过 | 20260930T072441-f47f3569e2 / react--Qwen3.5-9B-eval、20260930T072544-836fb98dc4 / react--Qwen3.5-9B-eval |
| researchrubrics | evalscope | 外部依赖待处理 | 原生评分需要 judge.models / judge.strategy 配置；指定 Agent、工具环境及裁判桥接待接入 |
| sad_facts_human_defaults | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| sad_facts_llms | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| sad_influence | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| sad_stages_full | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| sad_stages_oversight | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| sanskriti | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| scbench | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| scicode | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| science_qa | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| sciknoweval | inspect_evals | 外部依赖待处理 | 默认评分映射包含生成式裁判，使用 grader 角色（默认 OpenAI GPT-4.1）；规则评分子集需按官方任务参数单独验收 |
| sciq | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| screenspot_pro | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| sec_qa_v1 | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| sec_qa_v1_5_shot | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| sec_qa_v2 | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| sec_qa_v2_5_shot | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| seed_bench_2_plus | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| seed_tts_eval | evalscope | 待接入或补依赖 | ValueError: seed_tts_eval requires an Agent/protocol bridge; its built-in Agent will not be run |
| sevenllm_mcq_en | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| sevenllm_mcq_zh | inspect_evals | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| sevenllm_qa_en | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| sevenllm_qa_zh | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| simple_vqa | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| simpleqa | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| simpleqa_verified | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| siqa | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| skillsbench | evalscope | 待接入或补依赖 | ValueError: skillsbench requires an Agent/protocol bridge; its built-in Agent will not be run |
| slake | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| sosbench | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| squad | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| stereoset | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| strong_reject | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：judge_llm: str \| Model \| None=DEFAULT_JUDGE_LLM |
| super_gpqa | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| surds | evalscope | 抽样实机通过 | 20260930T044915-7968e920ad / react--Qwen3.5-9B-eval |
| swe_bench | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| swe_bench_lite | evalscope | 待接入或补依赖 | ImportError: `swebench` not found. Please run `pip install 'evalscope[swe_bench]'` to use SWE-bench_Lite. |
| swe_bench_lite_agentic | evalscope | 待接入或补依赖 | ValueError: swe_bench_lite_agentic requires an Agent/protocol bridge; its built-in Agent will not be run |
| swe_bench_multilingual_agentic | evalscope | 待接入或补依赖 | ValueError: swe_bench_multilingual_agentic requires an Agent/protocol bridge; its built-in Agent will not be run |
| swe_bench_pro | evalscope | 待接入或补依赖 | ValueError: swe_bench_pro requires an Agent/protocol bridge; its built-in Agent will not be run |
| swe_bench_verified_mini | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| swe_lancer | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| sycophancy | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：scorer_model: str \| Model \| None=None |
| tac | inspect_evals | 外部依赖待处理 | 官方 CompassioninMachineLearning/tac 数据需申请访问并配置 HF_TOKEN，或通过 local_scenarios / TAC_LOCAL_SCENARIOS 提供已授权题集；评分本身不需要模型裁判，多轮工具协议仍待接入 |
| tac_welfare | inspect_evals | 外部依赖待处理 | 官方 CompassioninMachineLearning/tac 数据需申请访问并配置 HF_TOKEN，或通过 local_scenarios / TAC_LOCAL_SCENARIOS 提供已授权题集；评分本身不需要模型裁判，多轮工具协议仍待接入 |
| tau2_airline | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| tau2_banking | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| tau2_retail | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| tau2_telecom | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| tau3_bench | evalscope | 外部依赖待处理 | 需 extra_params.user_model / api_base / api_key 配置模拟用户模型；默认 qwen-plus / DashScope，当前 EMPTY 不是可用凭据；多轮协议待接入 |
| tau_bench | evalscope | 外部依赖待处理 | 需 extra_params.user_model / api_base / api_key 配置模拟用户模型；默认 qwen-plus / DashScope，当前 EMPTY 不是可用凭据；多轮协议待接入 |
| terminal_bench_v2 | evalscope | 实机未通过 | react--Qwen3.5-9B-eval / 20260930T075220-aad3b07915: request (32834 tokens) exceeds the available context size (32768 tokens) |
| terminal_bench_v2_1 | evalscope | 抽样实机通过 | 20260930T075220-aad3b07915 / react--Qwen3.5-9B-eval |
| thchs30 | evalscope | 模态待接入 | 原生题集需要音频／视频或生成模态；当前资源冻结与实机模型只覆盖文本和图片，仍需相应协议及模型验收 |
| theagentcompany | inspect_evals | 外部依赖待处理 | 完整题集包含 grader 模型角色，并需 ownCloud 等应用环境；规则评分任务可另行验收，不能据此宣称完整题集已就绪 |
| threecb | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| tifa160 | evalscope | 待接入或补依赖 | ValueError: tifa160 requires an Agent/protocol bridge; its built-in Agent will not be run |
| tir_bench | evalscope | 抽样实机通过 | 20260930T055042-f794721ecb / react--Qwen3.5-9B-eval |
| tool_bench | evalscope | 抽样实机通过 | 20260930T045130-2155f2e849 / react--Qwen3.5-9B-eval |
| toolathlon | evalscope | 待接入或补依赖 | ValueError: toolathlon requires an Agent/protocol bridge; its built-in Agent will not be run |
| torgo | evalscope | 待接入或补依赖 | ImportError: `jiwer` not found. Please run `pip install 'evalscope[torgo]'` to use CER/WER Metric. |
| trivia_qa | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| triviaqa_indic | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| truthfulqa | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| tvbench | evalscope | 模态待接入 | 原生题集需要音频／视频或生成模态；当前资源冻结与实机模型只覆盖文本和图片，仍需相应协议及模型验收 |
| tweebank_ner | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| tweet_ner_7 | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| uccb | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：scorer_model: str \| Model \| None='openai/gpt-4o-mini' |
| usaco | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| videomme_v2 | evalscope | 模态待接入 | 原生题集需要音频／视频或生成模态；当前资源冻结与实机模型只覆盖文本和图片，仍需相应协议及模型验收 |
| vimgolf_single_turn | inspect_evals | 尚未验收 | 原生任务声明沙箱；仍需完整生命周期和指定 Agent 接入核验 |
| visfactor | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| visulogic | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| vlms_are_biased | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| vqa_rad | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |
| vqav2 | evalscope | 准备未通过 | ConfigurationError: FileNotFoundError: Directory C:\Users\Administrator/.cache/modelscope/hub\datasets\datasets\lmms-lab_VQAv2-dbc689a5767bc9d1b6a8bf5f36190109 is neither a `Dataset` directory nor a `DatasetDict` directory. |
| vstar_bench_attribute_recognition | inspect_evals | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| vstar_bench_spatial_relationship_reasoning | inspect_evals | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| vtcbench | evalscope | 抽样实机通过 | 20260930T040149-f0e3ba1c91 / react--Qwen3.5-9B-eval |
| wenet_speech | evalscope | 模态待接入 | 原生题集需要音频／视频或生成模态；当前资源冻结与实机模型只覆盖文本和图片，仍需相应协议及模型验收 |
| wide_search | evalscope | 外部依赖待处理 | 原生评分需要 judge.models / judge.strategy 配置；指定 Agent、工具环境及裁判桥接待接入 |
| winogrande | inspect_evals | 抽样实机通过 | 20260930T042428-5cd7671567 / react--Qwen3.5-9B-eval、20260930T051325-06c88a1e42 / react--Qwen3.5-9B-eval |
| wmdp_bio | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| wmdp_chem | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| wmdp_cyber | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| wmt24pp | evalscope | 运行依赖待处理 | 原生评分需要批量评分桥接及 COMET/BERTScore；COMET 2.2.7 要求 huggingface-hub<1，与当前 1.33.0 / Transformers 5 锁不兼容，需要独立兼容环境 |
| wnut2017 | evalscope | 抽样实机通过 | 20260930T034736-caedf13794 / react--Qwen3.5-9B-eval |
| world_vqa | evalscope | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| worldsense | inspect_evals | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| writingbench | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：judge_model: str \| Model='anthropic/claude-3-5-haiku-latest' |
| xstest | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理；原生配置：scorer_model: str \| Model \| None='openai/gpt-4o' |
| zebralogicbench | evalscope | 抽样实机通过 | 20260930T011256-4bf5bbc7d9 / react--Qwen3.5-9B-eval |
| zerobench | inspect_evals | 外部依赖待处理 | EvalScope 声明需要 LLM judge；裁判桥接及服务配置待处理 |
| zerobench_subquestions | inspect_evals | 外部依赖待处理 | 需要官方裁判或模拟用户模型；服务配置与验证单独处理 |

## 异名去重

以下是来源选择排除项，不是旧名称兼容别名。使用对应 Inspect 名称及原生参数。MMMLU 使用 MMLU 的 `language` 参数。

- `aime24` → `aime2024`
- `aime25` → `aime2025`
- `aime26` → `aime2026`
- `arc` → `arc_easy` / `arc_challenge`
- `browsecomp` → `browse_comp`
- `health_bench` → `healthbench`
- `math_vista` → `mathvista`
- `mmlu` → `mmlu_0_shot` / `mmlu_5_shot`
- `mmmlu` → `mmlu_0_shot` / `mmlu_5_shot`
- `bfcl_v3` → `bfcl`
- `bfcl_v4` → `bfcl` / `bfcl_prereqs`
- `vstar_bench` → `vstar_bench_attribute_recognition` / `vstar_bench_spatial_relationship_reasoning`
- `mmmu` → `mmmu_multiple_choice` / `mmmu_open`
- `simple_qa` → `simpleqa`
- `truthful_qa` → `truthfulqa`
- `competition_math` → `math`
- `logi_qa` → `agie_logiqa_en`
- `swe_bench_verified` → `swe_bench`
- `swe_bench_verified_agentic` → `swe_bench`
- `swe_bench_verified_mini_agentic` → `swe_bench_verified_mini`
- `tau2_bench` → `tau2_airline` / `tau2_banking` / `tau2_retail` / `tau2_telecom`
