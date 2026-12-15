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

这会在 `.venv/` 中安装当前仓库的 `memory-evals` 命令、DuckDB 和 Ruff，并按 [requirements.txt](requirements.txt) 重新安装 `octop-memory==1.0.7` 的发布包，替换同名的本地可编辑安装。测试其他源码版本时请使用独立环境。旧入口 `python -m pure_memory` 和根目录的 HaluMem 脚本继续可用。

`make doctor` 可单独检查依赖一致性、实际导入路径、临时 SQLite 记忆库和 CLI。用 `.venv/bin/memory-evals list` 查看已注册的数据集。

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

真正评测 Octop 时，用 `--system octop` 并配置[提炼模型](configs/models.example.toml)。`--offline-score` 只跳过语义判分，Octop 写入仍会调用提炼模型。加上 `--checkpoints` 可在提问前保存 SQLite 备份，随后用 `recall` 比较不同的 K 值。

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
