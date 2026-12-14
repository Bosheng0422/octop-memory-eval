# Octop Memory 组件评测

在评测仓库根目录执行。准备、回放、判分和报告彼此独立。数据目录不入 Git。原有组件评测只在提炼或语义裁判时使用模型。可选的本地回答回放单独运行。结果用于 Octop 组件诊断，不等同于上游榜单分数。

## 检索对比

Python 3.12 环境中运行 `python -m pip install -r requirements.txt`。下面的命令在独立评测仓库根目录执行。评测开发版本时，将对应检出的 `src` 加到 `PYTHONPATH`，同时安装该版本需要的依赖。已发布包可跑原话检索，项目切换、说话人和超时回放的完整行为需要 [Memory #123](https://github.com/TencentCloud/octop-memory/pull/123)。模型工具验证可配合 [Harness #385](https://github.com/TencentCloud/octop-harness/pull/385)。

| 想验证什么 | 入口 |
|---|---|
| 原话查证、版本增退、其他系统返回的证据 | `python -m pure_memory benchmark`，不调用模型 |
| 提炼、自动召回、离线或语义判分 | `python -m pure_memory run`、`score`、`report`，系统由 `systems.registry` 管理 |
| 项目切换、追问和原话回读 | `python -m evals.recall.workflow --interactive`，使用临时库 |
| 本地回答和工具调用 | 下方模型回放，仅使用已安装的本地模型 |

### 比较两个 Memory 版本

先按下方「重新准备」生成数据，或用 `--prepared` 指定包含各数据集目录的路径。默认读取 `runs/prepared/{locomo,longmemeval-s,beam,timlmembench}/cases.jsonl`。可加 `--datasets locomo beam` 选择子集。新输出目录必须不存在。

```sh
PYTHONPATH=/path/to/base/src python -m pure_memory benchmark --out runs/base
PYTHONPATH=/path/to/candidate/src python -m pure_memory benchmark --baseline runs/base --out runs/candidate
```

打开 `runs/candidate/index.html`。每组单独列出首条命中、前五命中、证据齐全、无答案仍返回及检索 P95。机器可读汇总在 `index.json`。每套的 JSON 包含输入 SHA-256、实际导入的 Memory 源码哈希、分项结果和逐题变化。也可把旧版 `evals.recall.evidence` 结果按 `<dataset>.json` 命名放在基线目录。运行时顺序写入各套文件，全部完成才生成汇总。汇总不会导出对话正文。

- 每份历史独立建临时 SQLite 库，逐场注入已可见的原话，调用 `MemoryService.search`。LongMemEval-S 按会话去重，其余三套按对话轮次。只有具备标注证据的题进入命中分母，拒答题和没有标注的题单列。数据哈希、题目集合、模式和 K 必须相同。
- 仅做等价性验证时，在第二条命令加 `--require-identical`。使用新目录，逐题校验整个有序返回的指纹，包括无答案题。变化会写入 `changed_responses` 并返回非零。计时不参与指纹。并发超时、时效性等可能改变结果，比较时请保持相同环境和串行负载。
- 单套命令仍可用，例如 `python -m evals.recall.evidence locomo --prepared runs/prepared --out runs/one.json`。数据集的分数不能直接相加。检索命中也不代表最终答案正确。

### 对比其他系统

已实现的完整回放系统有 `octop`、`no-memory`、`full-context`。用 `pure_memory run --system` 固定同一数据、截断、模型与 K 分别运行，再用 `pure_memory report` 汇总。全上下文对照没有 Top-5 排名，单独解读。

对尚未接入注册表的系统，可离线导入其排序结果，统一按相同标注重新计分。每套准备一个 `<dataset>.json`，从基线文件复制 `spec`，`rows` 只给出 `用户ID/题目ID` 和最多五个有序原话轮次 ID。以下为结构示例。

```json
{
  "system": "example-system-v1",
  "spec": {"dataset": "locomo", "sha256": "replace-with-input-digest", "k": 5, "mode": "raw-turns-v1"},
  "rows": {"u1/q1": ["turn-3", "turn-1"], "u1/q2": []}
}
```

```sh
python -m pure_memory benchmark --datasets locomo --baseline runs/base --predictions runs/external --out runs/paired
```

同一题不得重复轮次，不得缺题或多题，未命中要显式传空列表。即使是按会话计分的 LongMemEval-S，也要提供原始轮次 ID，评测器会按当时可见历史映射到会话。导入结果没有本地响应指纹和延迟，不支持严格等价检查。导入器可核实引用及输入一致性，无法证明外部系统生成结果时未读取未来数据。需要单独记录对方配置与执行过程。未接入的服务不会被自动调用。

### 模型回放和合成回归

下面的模型命令使用回环地址上的 Ollama，默认 `qwen3:4b`，可加 `--model`、`--port`。运行项目和工具回放时需安装兼容的 Octop Harness 及其 LangChain 依赖。原话短答案回放不依赖 Harness。所有文件使用新路径，只有显式 `--resume` 可继续匹配的旧运行。

```sh
python -m evals.recall.answers --out runs/answers.json
python -m evals.recall.answers --without-memory --out runs/control.json
python -m evals.recall.tool_answers --out runs/tools.jsonl
python -m evals.recall.long_answers --prepared runs/prepared --count 500 --out runs/long.jsonl
```

- `answers` 可加 `--transfer` 换一组提问。工具回放对比固定一次搜索和结构化动作选择，最多两次只读搜索。四个用例截断首次原话查证。分别比较实际查询、错答、拒答与重试。这里没有使用模型厂商的原生工具选择。
- `long_answers` 按题号哈希抽样，每类默认十题并保留全部拒答题。中断后用相同模型、源码、脚本和输入加 `--resume`。旧脚本哈希变化会拒绝续跑。严格短答案匹配会低估同义回答。
- 交互试用支持 `/demo`、`/history`、`/open 1`、`/new` 和 `/exit`。加 `--harness` 查看宿主实际的召回结果。
- `python -m evals.recall.run` 对比合成语料的 P@5 与 MRR，P@5 的分母是实际返回的前五项数。`python -m evals.recall.entity_cases` 可传 `--extra-per-project 0 32 384 --timing-runs 8` 及专用测试库 `--dsn`。`embedding` 需要服务端和向量依赖以及 `OCTOP_EMBEDDING_CONFIG`，会访问配置的嵌入服务。`native_indexes` 需要 sqlite-vec，可选 pgvector。数据库探测仅使用专用 `TEST_POSTGRES_DSN`。
- 开发与 CI 均使用 `python -m pip install -r requirements-dev.txt`，执行 `ruff check .`、`ruff format --check .`、`python -m unittest discover -v` 和 `python -m pytest evals/tests -q -rs`。缺少配套开发特性或 Harness 时，相关集成用例会标明跳过。对比运行时勿提交语料、数据库、个人配置或输出文件。

召回脚本和对应测试来自 [TencentCloud/octop-memory](https://github.com/TencentCloud/octop-memory/tree/2c21b8e88c36115d50dfad9440058381ff3ad156)，沿用其 [MIT 许可](../evals/LICENSE)。

## 本机已有材料

打开 `runs/prepared/index.html` 查看本机 17 套所选子集、单元数与边界。逐套文件在 `runs/prepared/<dataset>/`。每个目录含 manifest.json 和 cases.jsonl 或 tasks.jsonl。长轨迹另有共享 history.jsonl。原始数据依旧留在外部，不重复提交。仅有任务的集合要在对应环境收集历史后才能评测记忆。

```sh
.venv/bin/python -m pure_memory list
.venv/bin/python -m pure_memory run timlmembench --data runs/prepared/timlmembench --users 1 --out runs/timl-first --checkpoints --constrain-ids --offline-score
.venv/bin/python -m pure_memory recall --source runs/timl-first --out runs/timl-k3 --k 3
.venv/bin/python -m pure_memory score --out runs/timl-k3 --offline-score
.venv/bin/python -m pure_memory report runs/timl-first runs/timl-k3 --out reports/timl.html
```

run 默认使用本机 Ollama 的 qwen3:4b。准备目录按完整单元回放，省略 --users 会处理该准备目录的全部单元，长历史可能消耗大量时间和模型额度。临时 SQLite 按单元隔离。--checkpoints 为每个有题的历史边界创建独立 SQLite 备份，长跑时注意磁盘空间。recall 从校验通过的备份副本查询，不调用提炼模型。--replay-only 只回放并召回；score 读取已有 replay.jsonl，更新同目录的 scores.jsonl 和 summary.json。需要保留多套判分时使用独立目录。新建运行和报告不会覆盖同名输出。

## 重新准备

Python 3.12。基础依赖见根目录 requirements.txt，读取 Parquet 另装 requirements-data.txt。已在 octop-memory 1.0.7 上验证。下面的 DATA_ROOT 是已经下载的语料根目录，包含 user/、experience/ 上游检出文件与 data/ 下的 Hugging Face 语料。实际相对文件名见 [用户适配器](../datasets/user.py) 和 [经验适配器](../datasets/experience.py)。可选 manifest.json 提供源仓库提交号。准备结果单独记录 SHA-256。准备、检查和读取已准备的文件不会调用模型。

```sh
.venv/bin/python -m pure_memory check --root "$DATA_ROOT" --out runs/audit-new
.venv/bin/python -m pure_memory prepare all --root "$DATA_ROOT" --out runs/sample
.venv/bin/python -m pure_memory prepare locomo --root "$DATA_ROOT" --full --out runs/locomo-full
.venv/bin/python -m pure_memory prepare all --root "$DATA_ROOT" --full --out runs/prepared-new
```

check 扫描所选子集的全部结构和引用。prepare 默认每个来源或域取首个单元，--limit N 扩大采样，--full 遍历表中选定子集。PAL 按用户选取并展开多个查询，STATE 按每域测试题限制，SWE 保留完整经验库。任一来源失败会继续检查其他来源、记录错误并返回非零状态。--out 每次指定新目录。上游语料、参考文件、SQLite、模型结果只保存在本地。

## 数据范围和评分

| CLI 名称 | 本次选取 | 如何处理 |
|---|---|---|
| halumem | Medium | 逐场查询。非干扰记忆点对比当场候选和当时有效 Atom，问题证据另评。 |
| locomo | locomo10 | 每组历史末尾按 dia_id 评分。两人都以姓名前缀写入，可能混淆角色。第 5 类、错误引用及超出前缀的题另计。 |
| longmemeval-s | S cleaned | 每题独立构造历史。会话按出现位置编号，避免暴露 answer_ 前缀。按目标会话判分，拒答题另计。 |
| personamem | 32k | 每题只取 shared context 的指定前缀，排除 system 画像，正确选项只用于判分。 |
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

- [注册表](../datasets/catalog.py) 将各适配器映射到 fact、turn、session、context、trace 或 task。新增数据集在这里声明提问边界、模式和范围。
- [回放](../runner/replay.py) 每场只把 dialogue 传给 [UserMemory.ingest](../session_memory.py)。[写入观察](../runner/ingest.py) 捕获晋升前的候选，保留真正写入的 ID。trace.candidates_pending 是写入时的快照，trace.candidates 是晋升处理后的快照。旧记录缺少前者时使用后者。trace.atoms 是当场变更，trace.decisions 存决策，trace.raw 存捕获结果。
- 每题使用独立 probe 线程，实际 snippets 和 rendered 保存在 replay.jsonl。检查点在查询前保存，后续场次无法影响历史问题。
- [判分](../evaluators/scoring.py) 按单元还原各场有效 Atom。HaluMem 需要根目录 README 中的上游检出或 HALUMEM_REPO，使用上游 0/1/2 完整性提示词，长列表分批取最高分。来源指标只表示追溯到相应轮次或会话。语义充分性独立判断，肯定判定需引用实际上下文，去除回显查询的页脚。
- [指标](../metrics/coverage.py) 按题内证据去重计算覆盖率。Hit@K 要求命中任一证据，all_evidence 要求全部命中。缺少正证据的题不进入该分母，空召回仍计入，部分覆盖、无效判分单列。分母为空返回 null。--offline-score 跳过语义判分，适用于 turn、session 和 trace，提炼仍需要模型。
- [报告](../runner/report.py) 汇总独立运行，读取 summary.json。各数据集指标单位不同，不能将不同分母的成绩平均成官方总分。

## 模型与兼容入口

[模型工厂](../providers/clients.py) 支持按角色（`extractor` / `reader` / `judge`）分别参数化配置，默认使用本机 Ollama（`qwen3:4b`）。优先级为 **CLI 参数 > `--model-config` 配置文件（TOML/JSON，示例见 [configs/models.example.toml](../configs/models.example.toml)） > 环境变量（`EVAL_<ROLE>_*`） > 默认值**。

支持四类 provider：`ollama`、`openai-compat`、`tencent-tokenhub`、`noop`。常用环境变量：`EVAL_<ROLE>_PROVIDER`、`EVAL_<ROLE>_MODEL`、`EVAL_<ROLE>_MODEL_HEAVY`、`EVAL_<ROLE>_BASE_URL`、`EVAL_<ROLE>_API_KEY`（或自定义 `EVAL_<ROLE>_API_KEY_ENV`、`EVAL_<ROLE>_CREDENTIAL_FILE`）、`EVAL_<ROLE>_INPUT_PRICE_PER_1M` / `OUTPUT_PRICE_PER_1M`。`--constrain-ids` 仅适用本机 Ollama。`BASE_URL` 传 API 根路径（如以 `/v1` 结尾），远程服务必须使用 HTTPS，密钥只通过环境变量或只读凭证文件提供，不会写入报告或 `manifest.json`。

被测系统可通过 `--system` 在 `octop`（默认，支持 `--recall-mode recall|search`）、`no-memory`（下限基线）与 `full-context`（上限/裁判校准基线，可选 `--max-context-chars`）之间切换。示例：

```sh
.venv/bin/python -m pure_memory run locomo --data runs/prepared/locomo --users 1 --system no-memory --offline-score --out runs/locomo-nomem
.venv/bin/python -m pure_memory run locomo --data runs/prepared/locomo --users 1 --model-config configs/models.example.toml --extractor-provider openai-compat --extractor gpt-4o-mini --judge-provider tencent-tokenhub --judge hy4-flash --out runs/locomo-custom
```

原始文件的 HaluMem 和 LoCoMo 入口保留，默认首个用户首场。--sessions 仅用于这两种原始文件。准备后的数据使用各自的评测边界。

```sh
.venv/bin/python -m pure_memory run halumem --data .cache/HaluMem-Medium.jsonl --out runs/halu-one
.venv/bin/python -m pure_memory run locomo --data "$DATA_ROOT/user/LoCoMo/data/locomo10.json" --out runs/locomo-one
.venv/bin/python -m unittest discover
```
