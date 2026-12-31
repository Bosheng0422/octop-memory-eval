"""HTML tables for same-caliber ranked evidence comparisons."""

from memory_evals.core.files import dump
from memory_evals.reporting.html import page

HEADERS = [
    "运行",
    "来源",
    "首条命中",
    "前K命中",
    "证据齐全",
    "无答案仍返回",
    "未标注",
    "P95 毫秒",
    "新增命中",
    "丢失命中",
    "完整响应变化",
]

NOTE = (
    "命中数按有标注证据的问题计算。会话模式统计会话，其余统计对话轮次。"
    "新增与丢失均指前K名命中变化。导入结果没有本地延迟。"
    "横线表示未测或没有适用样本。逐题排序见同目录 report.json，不含对话原文。"
)


def _label(environment):
    system = environment.get("system") or "unknown"
    if "predictions_sha256" in environment:
        return f"{system}（导入）"
    return system


def _fraction(summary, key, total):
    return f"{summary[key]} / {total}" if total else "—"


def _row(name, report):
    stats = report["summary"]
    total = stats["positive"]
    return [
        name,
        _label(report["environment"]),
        _fraction(stats, "hit@1", total),
        _fraction(stats, "hit@k", total),
        _fraction(stats, "all@k", total),
        _fraction(stats, "nonempty_negative", stats["negative"]),
        stats["unlabeled"],
        stats["p95_ms"] if stats["p95_ms"] is not None else "—",
        len(report["flips"]["gained"]) if "flips" in report else "—",
        len(report["flips"]["lost"]) if "flips" in report else "—",
        len(report["changed_responses"]) if "changed_responses" in report else "—",
    ]


def _prepare_out(out):
    if (out / "report.json").exists() or (out / "index.json").exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)


def write_report(report, out, index=None):
    _prepare_out(out)
    if index is None:
        dump(out / "report.json", report)
        rows = []
        if "baseline" in report:
            rows.append(
                _row(
                    "基线",
                    {
                        "summary": report["baseline"]["summary"],
                        "environment": report["baseline"]["environment"],
                    },
                )
            )
        rows.append(_row("本次", report))
        page(
            "原话证据检索 · 同口径对照",
            HEADERS,
            rows,
            out / "index.html",
            note=NOTE,
        )
        return
    dump(out / "index.json", index)
    rows = [
        _row(
            item["system"] or "unknown",
            {"summary": item["summary"], "environment": item["environment"]},
        )
        for item in index["systems"]
    ]
    page("跨系统排序证据对照", HEADERS, rows, out / "index.html", note=NOTE)
