# Octop Memory Evals

用公开数据集回放对话，观察 `octop-memory` 在写入、提炼、召回和上下文渲染各阶段保留了哪些证据。

| 想回答的问题 | 入口 | 结果 |
| --- | --- | --- |
| 哪条证据在哪一步丢失了？ | [多数据集组件评测](pure_memory/README.md) · `python -m memory_evals` | 逐场轨迹、证据覆盖率、跨运行对比 |
| 模型能选对个性化回复吗？ | [PersonaMem V1 四选一](#personamem-v1-四选一) | 选择题准确率、分题型结果、辅助诊断 |
| 模型拿到记忆后能答对吗？ | [HaluMem 专项问答](docs/halumem.md) · `python run_medium.py` | 模型回答、裁判结果、操作评分和本地面板 |

组件评测登记了 17 套数据集，其中 10 套提供诊断指标，1 套只回放轨迹，6 套仅准备任务。各项指标的分母见[数据范围和评分](pure_memory/README.md#数据范围和评分)。上述流程均不执行完整的 Octop 宿主 Agent 任务。

## 从这里开始

在仓库根目录运行以下命令。需要 Make 和带 `venv` 的 Python 3.12 或更高版本。默认使用 `python3.12`，也可指定 `make setup PYTHON=python3`。

```sh
make setup
```

这会在 `.venv/` 中安装当前仓库的 `memory-evals` 命令、DuckDB 和 Ruff，并按 [requirements.txt](requirements.txt) 重新安装 `octop-memory==1.0.9` 的发布包，替换同名的本地可编辑安装。可在面板的「版本管理」中安装其他发布版。旧入口 `python -m pure_memory` 和根目录的 HaluMem 脚本继续可用。

`make doctor` 可单独检查已安装版本是否与 `requirements.txt` 一致、实际导入路径、临时 SQLite 记忆库和 CLI。通过 make setup 更换内置版本后请重启面板，已有运行保留原始版本记录。用 `.venv/bin/memory-evals list` 查看已注册的数据集。

### 打开评测面板

安装环境后在仓库根目录执行 `make dashboard`，浏览器访问 [Octop Eval](http://127.0.0.1:8771/)。也可执行 `.venv/bin/memory-evals dashboard --port 8771`。面板自带静态资源，无需安装 Node.js。查看历史记录和保存配置都不会调用模型。

首次运行默认使用 .venv 内置的发布包。验证尚未发布的修复时，可将带有独立版本号的本地 wheel 安装到 `.venv/dashboard-engine/`，或将该路径链接到单独的安装目录。`make dashboard` 会显示内置版本。单独安装的版本会在独立环境中运行。用 `make dashboard DASHBOARD_ENGINE=` 可临时切回发布包。常规 CLI 和 `make doctor` 仍使用原来的环境。

1. 在「模型配置」分别选择提炼模型、回答模型和裁判模型，支持 Ollama、OpenAI 兼容接口和腾讯云 TokenHub。默认使用本机 Ollama 的 `qwen3:4b`。点击各自的「测试连接」可在保存前检查模型调用、各角色响应格式和耗时。测试只发送固定样例，每个模型最多发一次请求，独立的重模型在主模型通过后测试。探测不会保存配置，成功仅说明样例通过。远程调用可能产生费用，正式评测会向对应服务发送评测内容。
2. 「数据集」列出全部 17 套数据和本地准备状态。10 套可做组件诊断，STATE-Bench 仅回放，6 套仅展示任务信息。「已就绪」表示已找到清单和数据文件，启动时由运行器校验文件哈希。
3. 在「新建评测」查看本地数据的单元总数。以 PersonaMem 32K 为例，完整数据有 589 个独立单元，每个单元对应一道题和该题可见的会话历史。默认先跑第 1 个单元。可输入数量，或点「前 5」「前 10」「前 16」「全部」。面板按数据集顺序预览所选范围的会话、消息、题数和前 10 个单元 ID。Top K 留空时跟随本次选择的版本。选择「仅回放与召回」后可在运行总览点「追加判分」。PersonaMem V1 可选「四选一作答 + 充分性诊断」或「仅四选一作答」。其他支持语义判分的集合可选择「回放并判分」。
4. 在「评测总览」点击趋势图或「会话产物」查看原始消息、候选记忆、晋升决策、Atom、Episode 和召回上下文。Atom 曲线统计各场新增或更新的记录，当前有效数量见会话详情。点击「逐题判分」查看参考答案、裁判理由和依据。

「评测并发数」默认 1，下拉框始终列出该数据集可选的进程数，单个任务上限为 16。实际并发取所选进程数和独立单元数的较小值。只改并发数会保留评测范围。PersonaMem 32K 和 LongMemEval-S 可点「选前 16 个单元，用 16 个进程」同时设置范围与并发。已选范围超过 16 个单元时，点「使用 16 个进程」会保留全部已选单元。两种操作都要再点「确认启动」才会开始评测。LoCoMo 的 locomo10 全集有 10 个独立单元，最多使用 10 个进程。每个 Octop 单元独享 SQLite 记忆库，单元内的会话保持原始顺序。回放结束后，作答和判分也按单元并行。追加判分和补算四选一时可单独选择「判分并发数」。从指定会话续跑以及 HaluMem 的事实判分仍为串行。

同一面板可同时运行不同数据集，每个数据集同时只运行一个任务。运行中可继续点「新建评测」选择其他已就绪的数据集。面板自动刷新各任务的进度和日志，停止按钮只影响对应任务。进程数按任务分别计算，多任务会叠加内存、磁盘和模型服务负载。遇到 HTTP 429 可降低并发。不同单元可能先后完成，回放和逐题结果均按原始顺序写入。中断后只能从已写入的连续记录恢复，只有完整回放可以判分。

命令行可用 `--users 16 --workers 16` 选择前 16 个单元并发回放。对已有回放追加判分可用 `score --out 运行目录 --workers 16`。省略 `--workers` 时默认串行。

```sh
.venv/bin/python -m memory_evals run personamem --data datasets/prepared/personamem \
  --users 16 --workers 16 --checkpoints --replay-only --out runs/pm-first16
```

新建任务运行组件评测，输出到 `runs/<运行名>/`。PersonaMem V1 的主指标是四选一准确率，上下文充分率单独展示。PersonaMem V2 沿用上下文充分率。支持离线判分的数据集可按证据来源统计命中率。面板也能读取 `reports/<运行名>/` 下的 HaluMem Medium 专项问答报告，展示模型回答、正确率、遗漏和幻觉。创建专项问答报告仍使用 [HaluMem 脚本](docs/halumem.md)。

面板配置仅作用于从面板启动的新任务。使用 OpenAI 兼容接口时，可分别设置提炼、回答和裁判的单次请求超时秒数。留空沿用默认值。用 CPU 本地推理时，长提示词可能需要数分钟，可将超时设为 600 秒。测试连接仍限时 30 秒。

非密钥设置保存在 `.cache/eval-dashboard/models.json`，每次启动任务会在同目录的 `jobs/` 下保留配置快照。点击“保存配置”后，手动填写的 API Key 会以明文保存在运行面板的机器上，路径为 `.eval-secrets/dashboard.json`。在 macOS 和 Linux 上，目录权限为 `0700`，文件权限为 `0600`。该目录由 Git 忽略，请勿打包或共享。重启后按提炼、回答和裁判角色及服务地址分别读取。留空保留相同服务的密钥，勾选“清除本机保存的密钥”再保存即可删除。更换服务地址或提供商时，旧密钥不会被带过去。只测试连接不会保存密钥，环境变量中的密钥也不会写入文件。也可为 TokenHub 设置 `TOKENHUB_API_KEY`，或为兼容接口成对设置 `EVAL_EXTRACTOR_BASE_URL` 和 `EVAL_EXTRACTOR_API_KEY`，回答和裁判分别使用 `EVAL_READER_*` 和 `EVAL_JUDGE_*`。环境变量中的兼容接口密钥仅用于匹配的 API 地址。

面板只监听本机回环地址，没有多人账号和鉴权。云端运行时，在服务器执行 `make dashboard`，本机另开终端建立隧道，随后访问同一个本地链接。不要将端口直接暴露在公网。

```sh
ssh -N -L 8771:127.0.0.1:8771 user@server
```

### 在面板管理 octop-memory 版本

1. 打开[版本管理](http://127.0.0.1:8771/#versions)查看内置版本、已安装版本和 PyPI 发布记录。打开面板时会在后台查询 PyPI，成功后缓存一小时。点「检查更新」可立即刷新。查询只请求 octop-memory 的公开元数据，不会安装包、调用模型或启动评测。PyPI 不可用时仍可选择已安装版本。
2. 在目标版本旁点「安装」。服务器使用当前 Python 创建 `.cache/eval-dashboard/engines/<版本>/`，由 pip 安装 PyPI 上未撤回的正式版通用 wheel，按 PyPI 提供的 SHA-256 校验。通过导入检查后才可选择。需要 Python 3.12+、venv、外网访问 PyPI 和下载站点的权限。部分旧版本可能不支持当前评测接口。
3. 点「设为默认」可保存后续新建评测的初始选择。也可点某一行的「新建评测」或在新建窗口单次选择。安装、切换均无需重启，不影响运行中的任务。只有点击「确认启动」才会运行。无记忆和完整上下文基线不选择被测版本。
4. 组件回放子进程使用选定版本的 Python，直接执行本仓库的评测代码。独立环境忽略面板的 PYTHONPATH 覆盖。Top K、提炼预算和可选推理模式随所选版本变化。续跑自动沿用源运行版本，缺少时需先安装。追加判分复用已保存的召回结果。
5. 在「指标详情 → 回放环境与依赖版本」核对 Python、SQLite、软件包版本以及面板安装的 wheel 摘要。记录保存在运行目录的 `manifest.json` 中，模型和参数见 `models`、`system`、`overrides`。CLI 默认环境、`requirements.txt` 和 `make doctor` 不受面板切换影响。

### 提炼推理与用量

在「新建评测」选择 Octop Memory 后，按本次运行设置「记忆提炼推理模式」。每次新建默认「继承记忆库」，1.0.9 默认请求关闭候选和情节推理。可选档位取决于模型与记忆库。HY4 可选择「开启推理」「关闭推理」或「服务商默认」，最后一种会省略推理参数。无记忆、完整上下文基线和旧版库隐藏此项。模型配置页保留连接信息，探测使用面板内置版本的默认策略。推理模式不会写入模型设置，也不影响裁判。

同一版本的 CLI 可传 `--extractor-reasoning off`，也可在 `[extractor]` 设置 `reasoning = "off"` 或用 `EVAL_EXTRACTOR_REASONING=off`。若需使用面板安装的本地库，在命令前加 `PYTHONPATH="$PWD/.venv/dashboard-engine"`。保留模型、数据集、单元范围和版本不变，可分别运行 `off` 和 `high` 对照用量、耗时和质量。推理设置不同的实验会在版本比较中标记参数差异。

`trace.extraction.requests[].reasoning` 记录阶段、默认值、覆盖项、请求档位和实际发送的控制参数。`sent` 只表示已下发，是否生效要结合供应商报告的用量判断。`manifest.json` 的 `extractor_usage.by_reasoning` 按阶段、请求档位与发送状态分组，记录累计请求耗时、P95、输入和输出用量以及推理上报次数。推理用量包含在输出中。未上报时显示未知。并发请求的累计耗时可能超过任务实际用时。

供应商明确返回截断且全部正数输出用量均为推理时，支持该策略的记忆库会停止重试该阶段，标记 `reasoning_exhausted`。候选未提交时库会保留游标。面板续跑自动沿用源运行的推理模式。「按基准新建」会预填源运行的模式，可在启动前调整。普通输出截断或缺少推理用量时仍按库的预算策略处理。

### Octop Memory 原生基线

默认路径使用已安装的 `octop-memory`。`MemoryRuntime.extract` 只接收 `session_id`。库负责提炼分批、候选数量、输出预算、解析重试、晋升、Page 生成与情节提炼。`MemoryService.recall` 默认省略 `limit`。命令行锁定的正式版 1.0.9 默认召回 5 条，提炼使用自动预算，起始值为 2,048 tokens，实际输出上限以每条请求的 `max_tokens` 为准。`make dashboard` 的内置版本优先使用 `.venv/dashboard-engine` 中的库。使用其他构建时按该库的策略执行。页面生成可能调用额外的重模型。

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

`progress.log` 记录带时间的阶段切换、计数、请求耗时和归类后的错误。追加判分会继续写同一个日志文件。`progress.json` 是最近一次任务的进度快照。两者不记录提示词、对话原文、响应正文或 API Key。中断后已写入的会话仍可查看，未完成回放无法直接判分。支持自适应预算的 octop-memory 版本会按输入和模型反馈调整预算。面板按场分别记录“提高预算后提炼成功”和“拆分后提炼成功”，两种方式都用过时只计入拆分恢复。截断总数包含恢复成功的场次。进度日志记录实际请求上限与接口报告的输出量，有推理用量时单独列出。Eval 沿用安装版本的原生策略，不额外调整提炼预算或推理开关。完成判分后在 `scores.jsonl` 和 `summary.json` 查看逐题结果和汇总。

### 版本观测与升级基准

打开 [版本观测](http://127.0.0.1:8771/#benchmarks)。矩阵按评测项和实际运行时的 `octop-memory` 版本排列。「全部评测」列出可回放的组件评测和 HaluMem 专项问答。只提供任务定义的数据集不进入矩阵。已安装的各版本即使还没跑过也会显示「待评测」。同一格有多次运行时，优先显示固定基准或同配置的最近一次完整运行，点击成绩可以查看该版本的全部记录，点击单元范围可以核对这次的完整 ID 列表。同一版本有多次运行时，「累计覆盖」按相同数据指纹下的单元 ID 去重，只计完整回放。不同指纹分开展示。矩阵里的成绩始终对应单次运行。

新运行的 `manifest.json` 保存 `dataset_units`、有序的 `unit_ids` 和实际的 `workers`。旧记录从 `replay.jsonl` 或专项问答清单还原 ID。只有能核对本地数据指纹和实际单元的旧记录才标注前缀范围。即使数量相同，单元 ID 或顺序不同也不计算分差。

1. **升级前固定基准。** 选择数据集和一条已完成的原始运行，确认模型、样本量和 Top K，点「设为基准」。每项评测可固定一条，也可以临时选「对照起点」。PersonaMem V1 看四选一准确率，旧版充分性诊断单独分组。HaluMem 专项问答看回答正确率，其余组件评测按数据和判分方式看上下文充分率、召回命中率或提炼成功率。
2. **升级后复测。** 在「版本管理」中安装目标版本，进入「版本观测」后可点「按基准新建」并选择目标版本。使用标准召回方式且本地数据匹配时，面板会预填单元范围、评测并发数、运行阶段和 Top K 策略。模型沿用当前配置，启动前请与基准核对。使用默认 Top K 的运行会跟随新版库。专项问答仍通过 [HaluMem 脚本](docs/halumem.md) 生成。查看面板和固定基准均不会请求模型。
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

### PersonaMem V1 四选一

主指标采用[论文 §4.1、§4.4](https://arxiv.org/html/2504.14225#S4.SS1) 的判别式评测。只用当前问题检索，在历史截止点之后把可见上下文、基础资料、问题和四个原序选项交给回答模型。模型按[上游提示](https://github.com/bowen-upenn/PersonaMem/blob/main/inference.py#L49-L55) 给出最终选项。程序比对官方答案字母。未能解析出唯一选项计错，空召回仍作答。上下文充分率由另一个独立请求计算，不影响主分。可用 `--mcq-only` 跳过该请求。

- 在面板「模型配置」设置回答模型。旧配置缺少该角色时，读取 `EVAL_READER_*` 或默认使用本机 Ollama `qwen3:4b`。旧版已判分的运行可点「补算四选一」，复用原判分并另存一份。尚未判分的运行点「追加判分」。
- 命令行对旧运行使用 `score --source`，新目录只复制回放和必要的清单信息，不复制恢复点。已保存的充分性结果会复用。直接用 `score --out 原目录` 会重新判分并更新该目录。命令行配置独立于面板。
- `summary.json` 中 `mcq_accuracy` 为全体题目正确数和总数的比值，`mcq_by_kind` 按题型拆分，`context.sufficiency` 为辅助诊断。`scores.jsonl` 的 `questions[].mcq` 保存模型原文、预测字母、正确字母、对错和可见基础资料。

```sh
# 将原目录替换为已有的 PersonaMem V1 运行。无需重新提炼或召回。
.venv/bin/python -m memory_evals score --source runs/pm-old --out runs/pm-mcq \
  --reader-provider tencent-tokenhub --reader hy4

# 同一回答模型、相同题目范围，分别评测三种记忆输入。
for system in no-memory full-context octop; do
  .venv/bin/python -m memory_evals run personamem --data datasets/prepared/personamem \
    --system "$system" --users 1 --model-config configs/models.example.toml \
    --out "runs/pm-first-$system"
done
```

三组共用同一份基础资料。无记忆组没有历史，完整上下文组使用截止点之前的用户和助手对话，Octop 组使用实际召回。系统画像还包含兴趣和经历，只从中提取可识别的姓名、年龄或出生年、性别、族裔和职业。基础资料不进入记忆写入和检索。请核对模型上下文窗口、输入格式和 Top K，避免把本地结果直接当成论文同配置复现。

旧数据按题目 ID 从 `datasets/raw/data/PersonaMem-v1/` 补齐元数据，可用 `--personamem-raw` 指定其他目录。没有原始资料时，只有正确答案正文唯一匹配的旧题可按正文还原字母。出现重复选项需提供原始 `questions_32k.csv`。缺失基础资料的题目可通过 `mcq_accuracy.with_profile` 与总题数核对。

### 在新服务器上准备 PersonaMem V1 32K

只需运行下面一条命令，其中已包含 `make setup`。

```sh
make setup-personamem
```

首次运行从 [Hugging Face 的固定版本](https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1/tree/a8076d5608c93ba2a28983cd78aa99b01a163ae7) 下载两个源文件，生成 `datasets/prepared/personamem/` 下的 589 道题。已有标准化数据会校验后复用。下载文件和标准化数据均检查 SHA-256，校验失败时保留已有文件并停止。单独准备此集合不会改动全库索引。

以上命令不调用模型。正式回放前，按 [模型配置](configs/models.example.toml) 准备提炼、回答和裁判服务。默认使用本机 Ollama 的 `qwen3:4b`。使用远程 API 时通过环境变量提供密钥。搭配远程模型无需在评测机启动 Octop 服务或部署 GPU。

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

### 同口径排序证据对照

对 `turn` / `session` 数据集，可用同一准备集指纹、历史截止点和 Top-K 比较本地系统与外部系统的排序证据。TencentDB、MemOS 等尚未提供 live adapter 时，导入它们在相同截止点返回的轮次或会话 ID。导入文件需包含 `system`、`spec`（`dataset`、准备集 `sha256`、`k`、`mode`）和逐题 `rows`。程序会拒绝不匹配摘要、缺题、重复题目、重复轮次、未来轮次和超预算返回。报告不含对话原文。

```sh
.venv/bin/python -m memory_evals evidence locomo --data runs/sample/locomo \
  --system full-context --k 5 --out runs/locomo-full-evidence
.venv/bin/python -m memory_evals evidence locomo --data runs/sample/locomo \
  --from-run runs/full --k 5 --out runs/locomo-full-from-run
.venv/bin/python -m memory_evals evidence locomo --data runs/sample/locomo \
  --predictions runs/tencentdb-locomo.json --k 5 --out runs/locomo-tencentdb
.venv/bin/python -m memory_evals evidence locomo --data runs/sample/locomo \
  --predictions runs/memos-locomo.json --k 5 --baseline runs/locomo-full-evidence \
  --out runs/locomo-memos
.venv/bin/python -m memory_evals compare-evidence \
  runs/locomo-full-evidence runs/locomo-tencentdb runs/locomo-memos \
  --out reports/locomo-ranked
```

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
| 如何接入其他系统 | 实现 `MemorySystem`，在 [systems/registry.py](memory_evals/systems/registry.py) 注册。已有 [no-memory 和 full-context](memory_evals/systems/baselines.py) 两组对照。TencentDB、MemOS 等外部系统目前通过排序证据导入做同口径对照。 |
| 如何对照排序证据 | [evaluators/ranked.py](memory_evals/evaluators/ranked.py) 按同一数据指纹、历史截止点和 Top-K 给排序 ID 打分。[runner/evidence.py](memory_evals/runner/evidence.py) 导入外部预测或重评本地运行。 |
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
