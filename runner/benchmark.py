"""Raw-history evidence benchmark. Neither extraction nor model credentials are needed."""

import json
from pathlib import Path

from evals.recall.evidence import DATASETS, evaluate
from runner.report import page


def add_command(commands):
    cmd = commands.add_parser(
        "benchmark", help="Replay or compare ranked raw evidence without an LLM"
    )
    cmd.add_argument("--prepared", type=Path, default=Path("runs/prepared"))
    cmd.add_argument("--datasets", choices=DATASETS, nargs="+", default=DATASETS)
    cmd.add_argument("--out", type=Path, required=True, help="New result directory")
    cmd.add_argument(
        "--baseline", type=Path, help="Directory of earlier <dataset>.json reports"
    )
    cmd.add_argument(
        "--predictions", type=Path, help="Directory of external ranked turn IDs"
    )
    cmd.add_argument(
        "--require-identical",
        action="store_true",
        help="Fail if any complete ordered search response differs",
    )


def _label(source):
    if "predictions_sha256" in source:
        return source["system"] + "（导入）"
    return "Octop · " + source["code_sha256"][:10]


def _row(name, role, result):
    stats = result["summary"]
    n = stats["positive"]

    def fraction(key, total):
        return f"{stats[key]} / {total}" if total else "—"

    return [
        name,
        role,
        _label(result["environment"]),
        fraction("hit@1", n),
        fraction("hit@5", n),
        fraction("all@5", n),
        fraction("nonempty_negative", stats["negative"]),
        stats["unlabeled"],
        stats["p95_ms"] if stats["p95_ms"] is not None else "—",
        len(result["flips"]["gained"]) if "flips" in result else "—",
        len(result["flips"]["lost"]) if "flips" in result else "—",
        len(result["changed_responses"]) if "changed_responses" in result else "—",
    ]


def benchmark(args):
    if len(set(args.datasets)) != len(args.datasets):
        raise ValueError("choose each dataset once")
    if args.require_identical and (not args.baseline or args.predictions):
        raise ValueError(
            "--require-identical needs a local --baseline and local results"
        )
    for dataset in args.datasets:
        files = [args.prepared / dataset / "cases.jsonl"]
        for source in (args.baseline, args.predictions):
            if source is not None:
                files.append(source / f"{dataset}.json")
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(path)
    args.out.mkdir(parents=True, exist_ok=False)
    index = {}
    rows = []
    changed = 0
    for dataset in args.datasets:
        filename = f"{dataset}.json"
        result = evaluate(
            dataset,
            args.prepared,
            baseline=args.baseline / filename if args.baseline else None,
            strict=args.require_identical,
            predictions=args.predictions / filename if args.predictions else None,
        )
        with (args.out / filename).open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False)
        if "baseline" in result:
            rows.append(_row(dataset, "基线", result["baseline"]))
        rows.append(_row(dataset, "本次", result))
        changed += len(result.get("changed_responses", []))
        index[dataset] = {
            k: v for k, v in result.items() if k not in ("rows", "by_kind")
        }
        print(dataset, len(result["rows"]), "questions", result["summary"], flush=True)
    page(
        "原话证据检索 · Top 5",
        [
            "数据集",
            "运行",
            "来源",
            "首条命中",
            "前五命中",
            "证据齐全",
            "无答案仍返回",
            "未标注",
            "P95 毫秒",
            "新增命中",
            "丢失命中",
            "完整响应变化",
        ],
        rows,
        args.out / "index.html",
        note="命中数按有标注证据的问题计算。LongMemEval-S 统计会话，其他数据集统计对话轮次。"
        "新增与丢失均指前五名命中变化，完整响应变化只在严格对比时计算。横线表示未测或没有适用样本。"
        "逐题结果见同目录下以数据集命名的 JSON 文件。",
    )
    with (args.out / "index.json").open("x", encoding="utf-8") as stream:
        json.dump(index, stream, indent=2, ensure_ascii=False)
    print(args.out / "index.html")
    if changed:
        raise SystemExit(f"{changed} search responses changed, see {args.out}")
