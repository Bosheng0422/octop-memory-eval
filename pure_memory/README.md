# Octop Memory 组件评测

在评测仓库根目录执行。`python -m pure_memory` 和 `python -m memory_evals` 共用 [CLI 实现](../memory_evals/cli.py)。准备、回放、判分和报告彼此独立。数据目录不入 Git。[PersonaMem V1](../README.md#personamem-v1-四选一) 由回答模型作答，程序比对选项，裁判只负责辅助诊断。其余集合用于组件诊断。所有流程均未执行外部任务。

## 使用已准备的数据

在仓库根目录执行 `make setup` 安装环境，或使用 `make setup-personamem` 同时准备 PersonaMem V1 32K，详见[环境说明](../README.md#从这里开始)。每套数据放在 `datasets/prepared/<dataset>/`，包含 `manifest.json` 和 `cases.jsonl` 或 `tasks.jsonl`。批量准备生成的 `index.html` 汇总子集、单元数与边界。长轨迹另有共享的 `history.jsonl`。仅有任务的集合要在对应环境收集历史后才能评测记忆。

```sh
.venv/bin/python -m pure_memory list
.venv/bin/python -m pure_memory run timlmembench --data datasets/prepared/timlmembench --users 1 --out runs/timl-first --checkpoints --constrain-ids --offline-score
.venv/bin/python -m pure_memory recall --source runs/timl-first --out runs/timl-k3 --k 3
.venv/bin/python -m pure_memory score --out runs/timl-k3 --offline-score
.venv/bin/python -m pure_memory report runs/timl-first runs/timl-k3 --out reports/timl.html
```

run 默认使用本机 Ollama 的 qwen3:4b。准备目录按完整单元回放，省略 --users 会处理该准备目录的全部单元，长历史可能消耗大量时间和模型额度。临时 SQLite 按单元隔离。`--checkpoints` 保存每场提问前的 SQLite 备份及单元内相邻会话之间的恢复点，长跑时注意磁盘空间。用 `--resume-from runs/原运行 --from-session 8 --replay-only --out runs/新运行` 从 S08 续跑，详见[按会话续跑](../README.md#从指定会话续跑)。recall 从校验通过的备份副本查询，不调用提炼模型。--replay-only 只回放并召回；score 读取已有 replay.jsonl，更新同目录的 scores.jsonl 和 summary.json。需要保留多套判分时使用独立目录。新建运行和报告不会覆盖同名输出。

## 重新准备

Python 3.12。基础依赖见根目录 requirements.txt，读取 Parquet 另装 requirements-data.txt。与主入口共用 `octop-memory==1.0.9`，可在仓库根目录执行 `make doctor` 核对版本。`check` 和 `prepare` 默认从 `datasets/raw/` 读取 `user/`、`experience/` 下的上游仓库和 `data/` 下的 Hugging Face 语料。其他位置可用 `--root` 指定。每套数据的加载函数在[注册表](../memory_evals/datasets/catalog.py)中指定。原始文件路径见[各数据集适配器](../memory_evals/datasets/)。可选 manifest.json 提供源仓库提交号。准备结果单独记录 SHA-256。准备、检查和读取已准备的文件不会调用模型。

```sh
.venv/bin/python -m pure_memory check --out runs/audit-new
.venv/bin/python -m pure_memory prepare all --out runs/sample
.venv/bin/python -m pure_memory prepare locomo --full --out runs/locomo-full
.venv/bin/python -m pure_memory prepare all --full --out datasets/prepared-new
```

check 扫描所选子集的全部结构和引用。prepare 默认每个来源或域取首个单元，--limit N 扩大采样，--full 遍历表中选定子集。PAL 按用户选取并展开多个查询，STATE 按每域测试题限制，SWE 保留完整经验库。任一来源失败会继续检查其他来源、记录错误并返回非零状态。--out 每次指定新目录。上游语料、参考文件、SQLite、模型结果只保存在本地。

## 数据范围和评分

| CLI 名称 | 本次选取 | 如何处理 |
|---|---|---|
| halumem | Medium | 逐场查询。非干扰记忆点对比当场候选和当时有效 Atom，问题证据另评。 |
| locomo | locomo10 | 每组历史末尾按 dia_id 评分。两人都以姓名前缀写入，可能混淆角色。第 5 类、错误引用及超出前缀的题另计。 |
| longmemeval-s | S cleaned | 每题独立构造历史。会话按出现位置编号，避免暴露 answer_ 前缀。按目标会话判分，拒答题另计。 |
| personamem | 32k | 只回放指定前缀内的用户与助手消息。回答模型可见提取的基础资料、记忆、题目和四个选项。主指标为四选一准确率，充分率仅供诊断。 |
| personamem-v2 | text 32k | 使用指定聊天文件，按参考答案检查上下文，不导入画像。 |
| beam | 100K | 会话末按 source_chat_ids 评分，剔除文本末尾的索引标记。 |
| timlmembench | 中文 canonical | 只使用起止窗口内的轮次，时间范围取起点。超出边界的证据标记 outside_window，不扩大输入。 |
| pal-bench | 中文 input | 每个查询只读更早的历史日志和对话，用标注需求检查上下文。 |
| longmemeval-v2 | small 文本 | 仅无图问题，每题按给定顺序还原指定轨迹。使用目标、动作及无障碍树，不使用内部思考或截图。 |
| swe-contextbench | Lite | 经验与测试 ID 隔离，按 issue 关联评分。未做时间因果筛选，不评价补丁。 |
| state-bench | 三域 | 训练对话写入，测试开场问题查询。只记录轨迹，无记忆正确率或环境成功率。 |
| evoagentbench | 四域 | 检查 train/test 哈希及互斥。工程、知识工作导出任务，网页和算法域仅有划分 ID。 |
| evomembench | CL-bench | 按 context_id 保留待执行任务，需执行器和 rubric 裁判。 |
| memoryarena | 五域 | 导出组内有序任务，需环境返回前序动作结果。 |
| evo-memory | AIME 2024 随仓样例 | 导出有序问题，需执行和真实反馈。 |
| tau2-bench | retail | 场景信息用于模拟器，需训练测试划分、领域工具与模拟器。 |
| clawwork | GDPval | 导出任务及参考文件相对路径，检查文件存在。需独立工作区、执行器与成品裁判。 |

最后六套只有 tasks.jsonl。run 会明确拒绝这些纯任务输入。未运行原生 Agent 或外部任务，未将测试问题、目标交付物、隐藏规则或评分标准转换为历史。仅有上下文标注的集合不计算来源命中率。没有会话时间的对话按合成时间排序，PersonaMem 两版按 24 条切块，不等同于原生时间关系。多题重复使用同一历史时，统计的回放消息数会大于去重后的原始消息数。

## 代码与输出

- [注册表](../memory_evals/datasets/catalog.py) 将各适配器映射到 fact、turn、session、context、trace 或 task。新增数据集在这里声明提问边界、模式和范围。
- [回放](../memory_evals/runner/replay.py) 每场只把 dialogue 传给 [UserMemory.ingest](../memory_evals/systems/octop/ingest.py)。[写入观察](../memory_evals/systems/octop/trace.py) 捕获晋升前的候选，保留真正写入的 ID。trace.candidates_pending 是写入时的快照，trace.candidates 是晋升处理后的快照。旧记录缺少前者时使用后者。trace.atoms 是当场变更，trace.decisions 存决策，trace.raw 存捕获结果。
- 每题使用独立 probe 线程，实际 snippets 和 rendered 保存在 replay.jsonl。检查点在查询前保存，后续场次无法影响历史问题。
- [判分](../memory_evals/evaluators/scoring.py) 按单元还原各场有效 Atom。HaluMem 需要[专项指南](../docs/halumem.md#在新环境运行)中的上游检出或 HALUMEM_REPO，使用上游 0/1/2 完整性提示词，长列表分批取最高分。来源指标只表示追溯到相应轮次或会话。语义充分性独立判断，肯定判定需引用实际上下文，去除回显查询的页脚。
- [指标](../memory_evals/metrics/coverage.py) 按题内证据去重计算覆盖率。Hit@K 要求命中任一证据，all_evidence 要求全部命中。缺少正证据的题不进入该分母，空召回仍计入，部分覆盖、无效判分单列。分母为空返回 null。--offline-score 跳过语义判分，适用于 turn、session 和 trace，提炼仍需要模型。
- [报告](../memory_evals/reporting/html.py) 汇总独立运行，读取 summary.json。各数据集指标单位不同，不能将不同分母的成绩平均成官方总分。

## 模型与兼容入口

[模型工厂](../memory_evals/providers/factory.py) 支持按角色（`extractor` / `reader` / `judge`）分别参数化配置，默认使用本机 Ollama（`qwen3:4b`）。优先级为 **CLI 参数 > `--model-config` 配置文件（TOML/JSON，示例见 [configs/models.example.toml](../configs/models.example.toml)） > 环境变量（`EVAL_<ROLE>_*`） > 默认值**。

支持四类 provider：`ollama`、`openai-compat`、`tencent-tokenhub`、`noop`。常用环境变量：`EVAL_<ROLE>_PROVIDER`、`EVAL_<ROLE>_MODEL`、`EVAL_<ROLE>_MODEL_HEAVY`、`EVAL_<ROLE>_BASE_URL`、`EVAL_<ROLE>_API_KEY`（或自定义 `EVAL_<ROLE>_API_KEY_ENV`、`EVAL_<ROLE>_CREDENTIAL_FILE`）、`EVAL_<ROLE>_INPUT_PRICE_PER_1M` / `OUTPUT_PRICE_PER_1M`。`--constrain-ids` 仅适用本机 Ollama。`BASE_URL` 传 API 根路径（如以 `/v1` 结尾），远程服务必须使用 HTTPS，密钥只通过环境变量或只读凭证文件提供，不会写入报告或 `manifest.json`。

被测系统可通过 `--system` 在 `octop`（默认，支持 `--recall-mode recall|search`）、`no-memory`（下限基线）与 `full-context`（上限/裁判校准基线，可选 `--max-context-chars`）之间切换。TencentDB、MemOS 等外部系统用 `evidence --predictions` 导入同一截止点的排序证据，再用 `compare-evidence` 对照。示例：

```sh
.venv/bin/python -m pure_memory run locomo --data datasets/prepared/locomo --users 1 --system no-memory --offline-score --out runs/locomo-nomem
.venv/bin/python -m pure_memory evidence locomo --data datasets/prepared/locomo --predictions runs/tencentdb-locomo.json --k 5 --out runs/locomo-tencentdb
.venv/bin/python -m pure_memory run locomo --data datasets/prepared/locomo --users 1 --model-config configs/models.example.toml --extractor-provider openai-compat --extractor gpt-4o-mini --judge-provider tencent-tokenhub --judge hy4-flash --out runs/locomo-custom
```

[Ollama 客户端](../memory_evals/providers/ollama.py) 默认关闭 `--constrain-ids`。启用后，`ConstrainedOllama` 在生成候选记忆时约束 JSON 结构，并把引用 ID 限制在本批对话中。它不读取答案，也不保证引用语义正确。比较两轮结果前，请核对 `manifest.json` 中的 `decoder` 和提炼模型配置。PersonaMem V1 在判分阶段使用 Reader，HaluMem 问答流程见 [HaluMem 专项指南](../docs/halumem.md)。

原始文件的 HaluMem 和 LoCoMo 入口保留，默认首个用户首场。--sessions 仅用于这两种原始文件。准备后的数据使用各自的评测边界。

```sh
.venv/bin/python -m pure_memory run halumem --data datasets/raw/data/HaluMem/HaluMem-Medium.jsonl --out runs/halu-one
.venv/bin/python -m pure_memory run locomo --data datasets/raw/user/LoCoMo/data/locomo10.json --out runs/locomo-one
.venv/bin/python -m unittest discover
```
