# HaluMem 专项问答评测

[返回仓库导读](../README.md) · [多数据集纯记忆评测](../pure_memory/README.md)

以下命令在仓库根目录执行。根目录脚本保留旧命令，具体实现位于 [memory_evals/halumem](../memory_evals/halumem/)。专项流程会调用提炼、作答和裁判模型。首次使用请先看[环境准备](#在新环境运行)。

早期 HaluMem-Medium 基线使用 `octop-memory==1.0.5`。当前依赖见 [requirements.txt](../requirements.txt)。完整数据包含 20 位用户、1,387 段会话、60,146 条消息、14,948 个参考记忆点和 3,467 道题。数据集未指定时区，程序按 UTC 解释原始发言时间。

## 源码导读

**先看提炼时，读 `store.load_users()` → `run_medium.run()` → `UserMemory.ingest()`。** 在 `ingest()` 里可以跟到最关键的两个调用，`runtime.capture()` 保存原话，`runtime.extract(promote=True)` 触发 Octop 提炼并处理候选。

```text
.cache/HaluMem-Medium.jsonl
  └─ store.py 读取数据 → run_medium.py 逐场回放
       ├─ dialogue → ingest.py → Octop capture / extract → 写入 SQLite
       │                  └─ 回读原话、候选、正式记忆、情节和处理日志
       ├─ question → ingest.py 召回 → evaluators/halumem.py 作答
       └─ 回答、参考答案和标注证据 → evaluators/halumem.py 评分
       ↓
  reports/<运行名>/ → Markdown 报告与只读面板
```

| 模块 | 从哪个文件开始读 |
|---|---|
| 语料 | [`halumem/store.py`](../memory_evals/halumem/store.py) 校验并加载整份官方 JSONL。[`halumem/data.py`](../memory_evals/halumem/data.py) 读取首场单题样例，[`halumem/show_corpus.py`](../memory_evals/halumem/show_corpus.py) 打印样例。 |
| 批量提炼和召回 | [`halumem/run_medium.py`](../memory_evals/halumem/run_medium.py) 调度各场会话，[`systems/octop/ingest.py`](../memory_evals/systems/octop/ingest.py) 调 Octop 并保存轨迹。每位用户有独立的累积记忆库。 |
| 单题演示 | [`halumem/run_halumem.py`](../memory_evals/halumem/run_halumem.py) 调 [`systems/octop/single.py`](../memory_evals/systems/octop/single.py)，在临时库里写入历史并召回。单题和批量入口共用 [消息校验](../memory_evals/core/dialogue.py) 与 Octop 事件格式转换。 |
| 作答和评分 | [`evaluators/halumem.py`](../memory_evals/evaluators/halumem.py) 负责作答和单条裁判调用，[`halumem/grading.py`](../memory_evals/halumem/grading.py) 封装各项评分并汇总，[`halumem/score_operations.py`](../memory_evals/halumem/score_operations.py) 补算逐操作评测。 |
| 模型接入和续跑 | [`providers/ollama.py`](../memory_evals/providers/ollama.py) 对接 Ollama，[`providers/tencent.py`](../memory_evals/providers/tencent.py) 对接标准 TokenHub，[`providers/interactive.py`](../memory_evals/providers/interactive.py) 交接人工模型调用。[`halumem/prepare_tencent.py`](../memory_evals/halumem/prepare_tencent.py) 建立独立的续跑目录。 |
| 报告和面板 | [`halumem/summarize_medium.py`](../memory_evals/halumem/summarize_medium.py) 写 Markdown 报告。[`halumem/serve_report.py`](../memory_evals/halumem/serve_report.py) 提供只读 JSON 接口，[`halumem/viewer/app.js`](../memory_evals/halumem/viewer/app.js) 展示内容。 |

### 跟一条 Candidate 看处理结果

打开某次运行的 `users/<用户序号>/sessions/<会话序号>.json`。先在 `memory.candidates` 里看 `assertion` 和 `recommended_action`，再用候选的 `id` 找 `memory.decisions[].target_candidate_id`。日志里的 `action` 是 Octop 实际采取的动作，例如模型建议 `promote`，实际因为已有同样的事实而 `merge`。普通待审可直接查看候选的 `status`。要找模型读到的原文，用 `quote_event_id` 对照 `memory.raw.events[].id`。新增或变化的事实在 `memory.atoms`，如果合并复用了内容一样的旧事实，通过日志里的 `target_atom_id` 追踪。

## 腾讯云自动评分

批量命令默认通过腾讯云标准 TokenHub 调用 `hy4-flash`。大陆站使用广州地域的标准 API Key，在终端隐藏输入一次，或预先配置环境变量 `TOKENHUB_API_KEY`。使用量按该云账户的计费方式结算。个人 Token Plan 的单题交互流程见下方。[标准 API 鉴权与地域](https://cloud.tencent.com/document/product/1823/130078) · [模型列表](https://cloud.tencent.com/document/product/1823/130079) · [个人套餐适用范围](https://cloud.tencent.com/document/product/1823/130060)

这次换裁判保留了本地生成的回答、当时的召回和记忆快照。旧报告在 `reports/medium-user0`，腾讯云报告在 `reports/medium-user0-tencent`。每道题分别记录回答来源和裁判来源。仅给已保存回答换裁判时，在仓库内运行以下命令。

```sh
.venv/bin/python run_medium.py --user-index 0 --grade-existing-only --prompt-key
```

要完成剩余会话并取得全部 164 个腾讯云判分，运行下方第一条命令；新发生的提炼、回答和评分全部走腾讯云，已生成的回答继续复用。第二条命令单独启动云端评分报告的本地查看服务。[打开腾讯云记忆评测面板](http://127.0.0.1:8770/)

```sh
.venv/bin/python run_medium.py --user-index 0 --prompt-key
python3 serve_report.py --run-dir reports/medium-user0-tencent --port 8770
```

如需取得从第一段开始全程由云端生成的独立基线，可用 `--run-dir reports/medium-user0-tencent-fresh` 指向新目录。在新机器上可按下文准备 Python 与 HaluMem 数据，云端模式可跳过 Ollama 安装。新的全量运行使用 `run_medium.py --all-users --prompt-key`，结果默认在 `reports/medium-all-tencent`。逐操作评分读取该运行登记的裁判，使用标准 Key 环境变量后执行 `score_operations.py --run-dir reports/medium-all-tencent`。

### 在 Codex Cloud 续跑

在 Codex 的「Work in → Cloud」选择云环境，将迁移包放入该任务的工作区并解压。包内带有评测程序、固定版本的语料、评分提示和已保存的回答。按照包内说明创建 Python 环境后，运行 `.venv/bin/python run_medium.py --user-index 0`。云任务使用自己的文件系统，报告保存在同一任务的 `reports/medium-user0-tencent/`。

在环境中放行 `tokenhub.tencentmaas.com`，添加同一域可用的网络密钥 `TOKENHUB_API_KEY`，值使用腾讯云标准 API Key。运行器通过环境 HTTPS 代理在 443 端口访问腾讯云。腾讯云核算模型请求，Codex 核算云任务中的模型和工具用量。[Codex Cloud 环境配置](https://learn.chatgpt.com/docs/environments/cloud-environments) · [Codex 用量](https://learn.chatgpt.com/docs/pricing#included-usage)

## 复现原本地基线与查看记忆面板

进入仓库根目录，确保本机 Ollama 正在运行。下面三条命令分别用于自动评测第一位用户、打开只读面板服务，以及在运行中重新生成 Markdown 报告。评测结束时会自动生成报告。面板服务可在另一个终端运行，浏览器打开 [本机记忆评测面板](http://127.0.0.1:8769/) 即可实时查看。

```sh
.venv/bin/python run_medium.py --provider ollama-local --user-index 0
python3 serve_report.py --run-dir reports/medium-user0
python3 summarize_medium.py --run-dir reports/medium-user0
```

第一位用户有 65 段会话、2,806 条消息、718 个参考记忆点、164 道题。每次先按官方文件里的会话顺序写入并提炼当前对话，再逐题召回、回答和评分。没有问题的会话也会进入历史。每位用户有自己的 SQLite 文件，同一用户可以在不同会话多次遇到相同的问题。回放保留原始时间戳，Octop 自动召回沿用产品的时钟设置。单段不超过 16 条消息时，抽取输出上限为 2,048 token，长会话为 8,192 token。提炼仍遇到输出截断时，运行器把输入分成两个较小批次，用相同提示重新提炼，记录拆批大小和结果。拆批可能影响跨批事实的提炼。如果候选 JSON 格式错误，Octop 的重试会使用候选字段结构约束；证据和断言仍由模型生成。抽取和 QA 裁判使用本机 `qwen3:4b`，回答使用本机 `gemma:2b`。个人版腾讯云 Token Plan 的用法见下方单题交互说明。

面板左侧选择会话，右侧可在「记忆变化」「问答评测」「对话原文」之间切换。可从事实卡回看原话，从题目查看实际召回、模型作答与裁判理由。会话的新增事实、变化的旧事实、全部候选和情节分别保存。每次写入和每道题的结果落在 `reports/medium-user0/users/0/sessions/`，可直接打开 JSON。评分跨进程中断后，重跑同一命令从检查点继续；已有写入、预测和评分均会复用。

全量运行使用单独的输出目录。以下第一条命令自动跑完 20 个用户的问答，第二条在已完成的会话快照上计算 HaluMem 的提取完整度、准确度、更新和汇总指标。操作评分按会话缓存，可以独立重跑。首位用户也可以用相同命令，将目录替换为 `reports/medium-user0`。

```sh
.venv/bin/python run_medium.py --provider ollama-local --all-users
.venv/bin/python score_operations.py --run-dir reports/medium-all
python3 summarize_medium.py --run-dir reports/medium-all
```

`systems/octop/ingest.py` 连接 Octop 的 `MemoryRuntime.capture`、`extract(promote=True)`、`MemoryService.recall`。写入端只接收本段真实对话，回答端只接收问题和当时的召回上下文。裁判在答案生成后读取标注；补算更新指标使用会话末尾单独保存的检索快照。分数反映当前 Octop、回答模型和本地裁判的组合。数据、运行数据库和含语料的报告通过 Git 忽略保存在本机。

## 腾讯云个人 Token Plan 的单题交互评测

使用仓库专用的 OpenCode 1.19.6 配置。默认模型 `hy4-flash` 同时在中国站通用和 Hy 个人套餐的清单内。腾讯云将个人版限定在受支持的交互式 AI 工具中，因此由人在 OpenCode 内逐次提交提示。Python 运行器在本地处理写入、检索和评分记录。计数器统计交给操作人的评测提示数；OpenCode 自身的附加请求以腾讯云用量为准。[个人版套餐说明](https://cloud.tencent.com/document/product/1823/130060) · [官方 OpenCode 接入](https://cloud.tencent.com/document/product/1823/130069)

1. 在仓库根目录的第一个终端启动 `./tencent-personal/open-chat.zsh`，按提示输入 Key，输入时不会回显。Key 只传给这次的 OpenCode 进程。确认模型是 `tencent/hy4-flash`，会话使用 `halumem` agent。此 agent 的文件、命令及其他工具权限已关闭。
2. 在第二个终端运行 `.venv/bin/python run_halumem.py --provider tencent-personal`。每次模型调用会打印一对编号文件，例如 `001-prompt.txt` 和 `001-response.txt`。
3. 用编辑器打开提示文件，复制全文到一个新的 OpenCode 对话。把可见回复原样保存到对应的回复文件，再回到第二个终端按 Enter。每个提示使用单独的对话，使回答模型只看到检索上下文，裁判单独看到标注。输入 `q` 可以结束。
4. 每题结束后查看 `reports/halumem-tencent-personal.json`。这个报告保存所配模型和交互方式；OpenCode 的系统提示也会影响结果，适合单题人工验证。

查看本题的**完整语料**可运行 `python3 show_corpus.py`。输出依次列出送入记忆系统的对话、召回时使用的问题和裁判读取的参考答案与证据。程序和预览共用数据读取器，并校验 HaluMem 文件的 SHA-256。

新检出仓库时，先按下文准备 Python、HaluMem 数据和上游评分代码。选择腾讯云模式时可跳过 Ollama 安装，在仓库内执行以下命令安装交互客户端。

```sh
npm install --prefix .cache/opencode-cli --no-audit --no-fund opencode-ai@1.19.6
```

## 本地重跑单题样例

进入本仓库，保持本机 Ollama 服务运行，使用 `qwen3:4b` 提炼记忆和评分，使用 `gemma:2b` 回答问题（需先按下文准备好数据和上游评分代码）。

```sh
.venv/bin/python run_halumem.py
```

报告写入 `reports/halumem-one.json`。同一段会话还有两道题，分别用 `--question-index 0` 和 `--question-index 2` 选择。用 `--report` 指定不同文件名可以保留各自结果。

## 在新环境运行

需要 Python 3.12 或更高版本、Git 和 Ollama。以下命令在本仓库内执行。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
mkdir -p .cache
git clone https://github.com/MemTensor/HaluMem.git .cache/HaluMem
curl -fL https://huggingface.co/datasets/IAAR-Shanghai/HaluMem/resolve/cb04336aa1b732d4b24f5186c552456b4099806e/HaluMem-Medium.jsonl -o .cache/HaluMem-Medium.jsonl
ollama pull qwen3:4b
ollama pull gemma:2b
.venv/bin/python run_halumem.py
```

模型调用指向本机的 Ollama。运行器验证整份数据的 SHA-256，从固定 Git 提交读取上游提示词；可通过 `--data` 和 `HALUMEM_REPO` 指向已有的文件和检出目录。

## 一条样例怎样走到分数

1. `run_halumem.py` 从选定的会话取出 12 条消息，每条分配稳定的消息 ID。用户画像、参考记忆点、问答标签保留在评测端。
2. `systems/octop/single.py` 把历史交给 `MemoryRuntime.capture()`。会话结束时调用 `extract(promote=True)`，记录候选、晋升结果、事实卡和证据 ID。模型按 octop-memory 的抽取提示读原始会话。
3. 在一个新的线程中，将原题传给 `MemoryService.recall()`，取自动召回渲染出的上下文。回答模型只看到这个上下文、题目和 HaluMem 的回答提示。即使召回为空也记录模型的实际回答。
4. `evaluators/halumem.py` 用 HaluMem 的 QA 提示将回答与参考答案、题目证据比较，输出 `Correct`、`Omission` 或 `Hallucination`。另外，用上游记忆完整度提示，将本题每个标注证据点与会话产生的全部事实卡比较。2 表示完整覆盖，1 表示部分覆盖，0 表示缺失或错误。

在报告里，沿着 `memory.snippets[].source_id → memory.atoms[].id → raw_event_ids → memory.raw.events[].id` 可回到发言原文。`memory.context` 是真正交给回答模型的内容；`qa_grade` 与 `evidence_point_grades` 是两项独立结果。

首次完整运行写入 12 条消息，产生 5 个候选，5 个均晋升为长期事实。自动召回返回 5 条，父母的生日排第 1，本人的生日证据排第 2，来源为 `s0-m02`。回答给出了正确日期，QA 裁判判为 `Correct`，本题唯一证据点的写入完整度为 2/2。这次运行共调用本机模型 7 次。

本地裁判使用上游原始提示词和标签，采用 Ollama 的 JSON 输出模式；上游默认解析 Markdown 代码块中的 JSON。可通过 `--model` 和 `--reader-model` 分别指定抽取／裁判模型和回答模型。报告中的完整度只覆盖所选题目的证据点，其分母与整段会话、整个 HaluMem 的抽取和更新指标不同。数据及上游评分代码按原作者的 CC BY-NC-ND 4.0 许可提供，下载缓存和含样例原文的运行报告仅保存在本地。[官方数据](https://huggingface.co/datasets/IAAR-Shanghai/HaluMem) · [评分代码](https://github.com/MemTensor/HaluMem/tree/d653749586bfc7d13f5b68e8851f52155b5b1650/eval)
