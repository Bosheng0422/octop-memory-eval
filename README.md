# Octop Memory Evals

用公开数据集回放对话，观察 `octop-memory` 在写入、提炼、召回和上下文渲染各阶段保留了哪些证据。

| 想回答的问题 | 入口 | 结果 |
| --- | --- | --- |
| 哪条证据在哪一步丢失了？ | [多数据集组件评测](pure_memory/README.md) · `python -m memory_evals` | 逐场轨迹、证据覆盖率、跨运行对比 |
| 模型拿到记忆后能答对吗？ | [HaluMem 专项问答](docs/halumem.md) · `python run_medium.py` | 模型回答、裁判结果、操作评分和本地面板 |

组件评测登记了 17 套数据集，其中 10 套提供诊断指标，1 套只回放轨迹，6 套仅准备任务。各项指标的分母见[数据范围和评分](pure_memory/README.md#数据范围和评分)。两条流程均不执行完整的 Octop 宿主 Agent 任务。

## 从这里开始

在仓库根目录运行以下命令。需要 Make 和带 `venv` 的 Python 3.12 或更高版本。默认使用 `python3.12`，也可指定 `make setup PYTHON=python3`。

```sh
make setup
```

这会在 `.venv/` 中安装当前仓库的 `memory-evals` 命令、DuckDB 和 Ruff，并按 [requirements.txt](requirements.txt) 重新安装 `octop-memory==1.0.8` 的发布包，替换同名的本地可编辑安装。测试其他源码版本时请使用独立环境。旧入口 `python -m pure_memory` 和根目录的 HaluMem 脚本继续可用。

`make doctor` 可单独检查已安装版本是否与 `requirements.txt` 一致、实际导入路径、临时 SQLite 记忆库和 CLI。升级后请重启面板，已有运行保留原始版本记录。用 `.venv/bin/memory-evals list` 查看已注册的数据集。

### 打开评测面板

安装环境后在仓库根目录执行 `make dashboard`，浏览器访问 [Octop Eval](http://127.0.0.1:8771/)。也可执行 `.venv/bin/memory-evals dashboard --port 8771`。面板自带静态资源，无需安装 Node.js。查看历史记录和保存配置都不会调用模型。

1. 在「模型配置」分别选择提炼模型和裁判模型，支持 Ollama、OpenAI 兼容接口和腾讯云 TokenHub。默认使用本机 Ollama 的 `qwen3:4b`。点击各自的「测试连接」可在保存前检查模型调用、结构化 JSON 响应和耗时。测试只发送固定样例，每个模型最多发一次请求，独立的重模型在主模型通过后测试。探测不会保存配置，成功仅说明样例通过。远程调用可能产生费用，正式评测会向对应服务发送评测内容。
2. 「数据集」列出全部 17 套数据和本地准备状态。10 套可做组件诊断，STATE-Bench 仅回放，6 套仅展示任务信息。「已就绪」表示已找到清单和数据文件，启动时由运行器校验文件哈希。
3. 以 PersonaMem 32K 为例，点「新建评测」，默认先跑 1 个单元。Top K 留空时跟随当前安装的库。选择「仅回放与召回」后可从运行总览点「追加判分」，复用原回放。直接选「回放并判分」会在全部回放结束后调用裁判。单元数填 0 为全量。每个面板进程同时执行一个任务，运行时可查看已写入的会话，停止后保留已写入的文件。只有完整回放可以判分。
4. 在「评测总览」点击趋势图或「会话产物」查看原始消息、候选记忆、晋升决策、Atom、Episode 和召回上下文。Atom 曲线统计各场新增或更新的记录，当前有效数量见会话详情。点击「逐题判分」查看参考答案、裁判理由和依据。

新建任务运行组件评测，输出到 `runs/<运行名>/`。PersonaMem 的主指标为上下文充分率，即召回内容能否支撑参考答案。支持离线判分的数据集可按证据来源统计命中率。面板也能读取 `reports/<运行名>/` 下的 HaluMem Medium 专项问答报告，展示模型回答、正确率、遗漏和幻觉。创建专项问答报告仍使用 [HaluMem 脚本](docs/halumem.md)。

面板配置仅作用于从面板启动的新任务。非密钥设置保存在 `.cache/eval-dashboard/models.json`，每次启动任务会在同目录的 `jobs/` 下保留配置快照。表单输入的 API Key 仅在服务运行期间保留，重启需重新输入。也可为 TokenHub 设置 `TOKENHUB_API_KEY`，或为兼容接口成对设置 `EVAL_EXTRACTOR_BASE_URL` 和 `EVAL_EXTRACTOR_API_KEY`，裁判使用相应的 `EVAL_JUDGE_*`。环境变量中的兼容接口密钥仅用于匹配的 API 地址。

面板只监听本机回环地址，没有多人账号和鉴权。云端运行时，在服务器执行 `make dashboard`，本机另开终端建立隧道，随后访问同一个本地链接。不要将端口直接暴露在公网。

```sh
ssh -N -L 8771:127.0.0.1:8771 user@server
```

### Octop Memory 原生基线

默认路径使用已安装的 `octop-memory`。`MemoryRuntime.extract` 只接收 `session_id`。库负责提炼分批、候选数量、输出预算、解析重试、晋升、Page 生成与情节提炼。`MemoryService.recall` 默认省略 `limit`。当前依赖 1.0.8 的候选和情节上限均为每次 2,048 tokens，默认召回 5 条。版本升级后按新库执行。页面生成可能调用额外的重模型。

评测集仍决定可见历史、会话边界、提问时机和隔离单元。模型、接口、凭证和判分方法由评测配置选择。评测在每个数据集会话边界触发提炼，不模拟宿主的空闲计时器。提炼角色的 `temperature` 和 `max_tokens` 由库传递。评测适配器不再按消息条数改写预算，不会给 Ollama 额外拆批、修复 JSON 或注入采样选项。若供应商本身有上下文、推理模式或输出限制，仍受供应商行为影响。

需要可比的基线时，请留空 Top K，采用默认的自动召回，不启用额外的来源 ID 约束。显式 `--k`、`--recall-mode search`、`--constrain-ids` 用于单独的对照实验。运行后可核对 `manifest.json` 的 `system.native_defaults`、`overrides`、`k_source` 和 `extractor_usage`。旧报告保留原始配置，建议用新目录运行，避免跨策略续跑。

- `replay.jsonl` 的 `trace.extraction.requests` 记录主回放中各次模型调用的层级、请求预算、耗时、结束原因和可用的 token 用量。未知用量计入缺失次数。请求元数据不保存密钥或模型正文。回放原有的对话与记忆内容需要妥善保管。
- `manifest.json` 与判分后的 `summary.json` 中的 `extraction` 按有待处理事件的提炼场次统计。一次提炼可以有多个模型调用。候选提炼失败、输出截断、解析异常、情节失败和页面失败分开记录。解析异常包含库重试后成功的场次。候选晋升率按晋升数除以候选数，未发生提炼时相应比率为空。
- 库报告的候选截断或解析失败会保留原始事件与问题，继续在原截止点召回和判分。这样失败样本仍进入评测。鉴权或服务不可用会中止主回放，写入 `extraction.json` 并保留已完成的轨迹，不生成可判分的最终清单。
- 面板的「指标详情」显示提炼质量和默认设置。点进会话的候选或晋升记录，可查看模型调用明细。查看提炼失败场次时请同时核对失败原因和实际用量。

### 查看执行阶段和日志

`make dashboard` 在当前终端前台运行 Web 服务。点「确认启动」后，面板通过子进程执行评测。关浏览器不会停止评测，退出面板进程会中断当前任务。远程长任务可在服务器的 tmux 会话中运行面板，退出 SSH 前保留会话。

新建任务时会预览本次单元、会话、消息和题数。PersonaMem 32K 每道题有独立历史前缀，每 24 条消息分一场，最后一场可少于 24 条。第一个单元共 8 场、177 条消息、1 道题。全集有 589 个单元、4,288 场会话。不同单元的会话数会变化。

面板在任务执行时约每 2 秒刷新。提炼按会话记录，召回发生在相应题目的历史截止点。模型调用期间显示正在等待的模型、当前场次或题号和等待时间。判分按题目统计处理进度，区分有效、无效和不适用。仅回放会跳过判分和报告，追加判分会复用已保存的回放。进度中的处理题数不能直接用作正确率或充分率的分母。

新版本启动的任务会在启动面板的终端打印阶段日志。「运行记录 → 日志」可以查看最近 160 条，也可以在仓库根目录另开终端查看完整日志。将下面的目录名替换为界面显示的实际运行目录。

```sh
tail -f runs/<运行目录>/progress.log
```

`progress.log` 记录带时间的阶段切换、计数、请求耗时和归类后的错误。追加判分会继续写同一个日志文件。`progress.json` 是最近一次任务的进度快照。两者不记录提示词、对话原文、响应正文或 API Key。中断后已写入的会话仍可查看，未完成回放无法直接判分。完成判分后在 `scores.jsonl` 和 `summary.json` 查看逐题结果和汇总。

### 版本观测与升级基准

打开 [版本观测](http://127.0.0.1:8771/#benchmarks)。矩阵按评测项和实际运行时的 `octop-memory` 版本排列。「全部评测」列出可回放的组件评测和 HaluMem 专项问答。只提供任务定义的数据集不进入矩阵。当前安装版本即使还没跑过也会显示「待评测」。同一格有多次运行时，优先显示固定基准或同配置的最近一次完整运行，点格子可以查看全部记录。

1. **升级前固定基准。** 选择数据集和一条已完成的原始运行，确认模型、样本量和 Top K，点「设为基准」。每项评测可固定一条，也可以临时选「对照起点」。HaluMem 专项问答看回答正确率，组件评测按数据和判分方式看上下文充分率、召回命中率或提炼成功率。
2. **升级后复测。** 更新依赖、执行 `make doctor` 并重启面板。使用标准召回方式且本地数据匹配时，可点「按基准新建」预填单元范围、运行阶段和 Top K 策略。模型沿用当前配置，启动前请与基准核对。使用默认 Top K 的运行会跟随新版库。专项问答仍通过 [HaluMem 脚本](docs/halumem.md) 生成。查看面板和固定基准均不会请求模型。
3. **查看变化。** 选中「观察运行」，面板会比对数据指纹、样本范围、模型参数、召回设置、会话输入和逐题有效判分。可比时显示分差、改善与退步的题目，点题目旁的运行可查看召回和裁判详情。切换矩阵指标还能看提炼成功率、截断率、冲突率、晋升率、召回覆盖率、用量和耗时。库原生默认值变化会单独提示。配置或有效样本不匹配时只并排展示，并列出原因。

基准只保存本地引用和运行摘要指纹。迁移机器时一起保存 `.cache/eval-dashboard/baselines.json`、`runs/` 和 `reports/` 下的原始产物。移除或修改基准的清单或成绩汇总后需重新固定。中断、续跑、重查召回、迁移记录、缺少版本或没有有效成绩的运行仅供排查。旧数据缺少版本时标记「版本未知」，缺失指标显示「—」。

### 从指定会话续跑

新建 Octop 组件评测时，面板默认勾选「保存会话恢复点」。打开「运行记录 → 查看 → 会话产物」，可从任意已写入的场次续跑。若 S08 提炼中断、只写完 S07，运行总览会直接显示「从 S08 续跑」。若 S08 已写入但候选提炼失败，也可从该场重试。

以 PersonaMem 32K 第一个单元为例，系统先校验 S01–S07 的记录，在独立的 SQLite 副本中恢复 S07 结束时的状态，然后只重新写入和提炼 S08 的 9 条消息，重新召回该题。若选择 S06，则同一单元的 S06–S08 都要重做。其他独立单元复用已写完的部分，未完成的部分继续执行。面板将结果另存为新运行，原始记录和得分保持不变。完成后可点「追加判分」。

命令行首次回放需加 `--checkpoints`。以下两条命令分开执行，第二条用于重试。请沿用原来的提炼模型配置，必要时给两条命令加上相同的 `--model-config`。

```sh
.venv/bin/python -m memory_evals run personamem --data datasets/prepared/personamem \
  --users 1 --checkpoints --replay-only --out runs/pm-first

.venv/bin/python -m memory_evals run personamem --data datasets/prepared/personamem \
  --resume-from runs/pm-first --from-session 8 --replay-only --out runs/pm-retry-s08
```

- `--from-session` 与面板的 S 编号一致，从 1 开始跨单元计数。续跑会继承原来的单元范围和 K 值，校验数据摘要、提炼模型、服务端点、Octop 版本与策略。原来使用 `--recall-mode search` 时续跑也需传入该选项。
- `resume.json` 记录恢复所需的配置。`checkpoints/6.after.sqlite.gz` 是 S07 结束后的压缩恢复点，`checkpoints/7.sqlite` 是 S08 提问前的快照。文件从 0 编号。每个单元最后一场之后会重置记忆库，无需再存一份场末恢复点。恢复点含对话和记忆，长跑时需预留磁盘空间。
- `manifest.json` 的 `resumed_from` 记录来源、起点和复用数量。`extraction` 汇总整条回放的提炼结果，包含复用记录。`extractor_usage` 只统计本次实际调用。重试结果应与首次跑分分开报告。
- 缺少 `resume.json` 和对应恢复点的旧运行只能查看已写入的轨迹。仅靠 `replay.jsonl` 无法精确还原当时的记忆库。

### 在新服务器上准备 PersonaMem V1 32K

只需运行下面一条命令，其中已包含 `make setup`。

```sh
make setup-personamem
```

首次运行从 [Hugging Face 的固定版本](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1/tree/a8076d5608c93ba2a28983cd78aa99b01a163ae7) 下载两个源文件，生成 `datasets/prepared/personamem/` 下的 589 道题。已有标准化数据会校验后复用。下载文件和标准化数据均检查 SHA-256，校验失败时保留已有文件并停止。单独准备此集合不会改动全库索引。

以上命令不调用模型。正式回放前，按 [模型配置](configs/models.example.toml) 准备提炼和裁判服务。默认使用本机 Ollama 的 `qwen3:4b`。使用远程 API 时通过环境变量提供密钥。搭配远程模型无需在评测机启动 Octop 服务或部署 GPU。

### 本地数据目录

17 套评测集统一放在仓库根目录的 `datasets/`，该目录由 Git 忽略。新克隆的仓库需要另行准备数据。

| 目录 | 内容 |
| --- | --- |
| `datasets/raw/` | 原始数据。上游仓库位于 `user/` 和 `experience/`，另行下载的语料位于 `data/`，版本记录见 `manifest.json`。 |
| `datasets/prepared/` | 标准化数据。按数据集读取 `cases.jsonl` 或 `tasks.jsonl`。批量准备时另有 `index.html` 清单。 |
| `runs/`、`reports/` | 回放结果、快照和报告。 |

`check` 和 `prepare` 默认读取 `datasets/raw/`，可通过 `--root` 指定其他目录。首次全量准备可运行 `.venv/bin/python -m memory_evals prepare all --full --out datasets/prepared`。已有数据时直接使用 `run`，重新准备请指定新的输出目录。

### 跑一次离线基线

下面的命令只需本地的 `datasets/raw/user/LoCoMo/data/locomo10.json`，不会调用模型。每次使用新的输出目录。

```sh
.venv/bin/python -m memory_evals prepare locomo --out runs/sample
.venv/bin/python -m memory_evals run locomo --data runs/sample/locomo \
  --system full-context --offline-score --out runs/full
.venv/bin/python -m memory_evals report runs/full --out reports/full.html
```

真正评测 Octop 时，用 `--system octop` 并配置[提炼模型](configs/models.example.toml)。`--offline-score` 只跳过语义判分，Octop 写入仍会调用提炼模型。加上 `--checkpoints` 可保存会话恢复点和提问前的 SQLite 备份，随后用 `recall` 比较不同的 K 值。

## 沿着一道题读代码

```text
datasets/raw/ → memory_evals/datasets/ → datasets/prepared/<dataset>/cases.jsonl
                                     ↓
                   runner/replay.py 按单元隔离、逐场回放
                        ├─ add_session(dialogue) → 写入轨迹
                        └─ search(question)      → 召回片段和上下文
                                     ↓
                        runs/<run>/replay.jsonl
                                     ↓
                  evaluators/ 逐条判分 → scores.jsonl
                                     ↓
                  metrics/ 汇总指标 → summary.json → reporting/ 输出 HTML
```

源码集中在 [memory_evals/](memory_evals/)，[cli.py](memory_evals/cli.py) 负责分发命令。标准答案和证据留在评测端，写入接口只接收该场对话和会话 ID。

| 想查或改什么 | 从哪个文件开始 |
| --- | --- |
| 数据格式和提问时机 | [datasets/catalog.py](memory_evals/datasets/catalog.py) 登记加载器、模式和时间边界。[datasets/prepare.py](memory_evals/datasets/prepare.py) 导出和校验输入。 |
| 用户隔离和逐场回放 | [runner/replay.py](memory_evals/runner/replay.py) 只使用 [MemorySystem 接口](memory_evals/core/system.py)。[core/dialogue.py](memory_evals/core/dialogue.py) 负责消息校验和时间标准化。 |
| Octop 记忆如何写入 | [adapter.py](memory_evals/systems/octop/adapter.py) → [trace.py](memory_evals/systems/octop/trace.py) → [ingest.py](memory_evals/systems/octop/ingest.py)。实际提炼和晋升由外部依赖 `octop-memory` 执行。 |
| 如何重查已有快照 | [runner/recall.py](memory_evals/runner/recall.py) 校验哈希，[snapshot.py](memory_evals/systems/octop/snapshot.py) 在临时副本上查询。 |
| 如何接入其他系统 | 实现 `MemorySystem`，在 [systems/registry.py](memory_evals/systems/registry.py) 注册。已有 [no-memory 和 full-context](memory_evals/systems/baselines.py) 两组对照。 |
| 提炼模型为何限制证据 ID | [providers/factory.py](memory_evals/providers/factory.py) 根据配置选择 [ollama.py](memory_evals/providers/ollama.py) 里的客户端。`--constrain-ids` 默认关闭。 |
| 如何计算分数 | [evaluators/scoring.py](memory_evals/evaluators/scoring.py) 恢复当时有效的 Atom 并追溯来源。[metrics/coverage.py](memory_evals/metrics/coverage.py) 汇总指标，[reporting/html.py](memory_evals/reporting/html.py) 生成对比页。 |

## 开发与验证

```sh
make setup
.venv/bin/python -m unittest discover -v
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

[tests/](tests/) 使用小样本和模型替身，运行时无需下载公开语料或提供 API Key。HaluMem 专项脚本继续使用本地 `.cache/` 缓存。迁移前的内部模块路径已变更，脚本中直接导入旧模块时请改用上表中的包路径。
