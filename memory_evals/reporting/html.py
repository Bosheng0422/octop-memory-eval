"""A standalone HTML index for the prepared datasets and explicit run directories."""

import json
from html import escape
from pathlib import Path


def page(title, headers, rows, path, *, note=""):
    def cells(row, tag):
        return (
            "<tr>" + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in row) + "</tr>"
        )

    html = """<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<style>body{font:15px/1.6 system-ui;color:#192f40;margin:4vw}h1{font-size:25px}td,th{padding:.7em;text-align:left;border-bottom:1px solid #d0dada}th{background:#edf5f4}td:first-child{white-space:nowrap;font-weight:600;color:#046158}table{border-collapse:collapse;width:100%}tr:hover{background:#f4f8f8}</style>"""
    html += f"<title>{escape(title)}</title><h1>{escape(title)}</h1>"
    if note:
        html += f"<p>{escape(note)}</p>"
    html += "<table>" + cells(headers, "th")
    html += "".join(cells(row, "td") for row in rows) + "</table></html>"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as target:
        target.write(html)


def inventory(index, path):
    modes = {
        "task": "任务准备",
        "context": "上下文支持度",
        "mcq": "四选一准确率",
        "turn": "原话来源",
        "fact": "标准记忆点",
        "session": "会话来源",
        "trace": "仅召回记录",
    }
    rows = []
    for _, item in index.items():
        counts = item["counts"]
        rows.append(
            [
                item["source"],
                item["subset"],
                modes[item["mode"]],
                item["units"],
                counts.get("sessions", "—"),
                counts.get("queries", "—"),
                item["boundary"],
                item["note"],
            ]
        )
    page(
        "Octop Memory · 数据准备清单",
        ["数据集", "选取范围", "验证方式", "单元", "会话", "问题", "历史边界", "说明"],
        rows,
        path,
    )


def compare(paths, path):
    def ratio(r):
        return f"{r['hits']}/{r['total']}" if r["total"] else "—"

    rows = []
    for folder in paths:
        r = json.loads((Path(folder) / "summary.json").read_text())
        run = r["run"]
        extraction = run.get("extraction", {})
        attempts = extraction.get("attempted", 0)

        def frequency(key):
            return f"{extraction[key]}/{attempts}" if attempts else "—"

        rows.append(
            [
                run["dataset"],
                Path(folder).name,
                run["extractor"],
                r.get("reader") or "—",
                ratio(r["mcq_accuracy"]) if "mcq_accuracy" in r else "—",
                r.get("judge") or "—",
                r["unit"],
                run["k"] or "—",
                run.get("octop_memory") or "—",
                "自动"
                if (run.get("extraction_budget") or {}).get("mode") == "auto"
                else (run.get("extraction_budget") or {}).get("max_tokens", "—"),
                frequency("failed"),
                frequency("truncated"),
                frequency("parse_errors"),
                ratio(r["storage"]["candidate_coverage"]),
                ratio(r["storage"]["atom_coverage"]),
                ratio(r["recall"]["hit_at_k"]),
                ratio(r["context"]["sufficiency"]),
            ]
        )
    page(
        "Octop Memory · 组件诊断（非官方榜单）",
        [
            "数据集",
            "运行",
            "提炼",
            "回答",
            "四选一准确率（PersonaMem V1 主指标）",
            "裁判",
            "标注",
            "K",
            "库版本",
            "提炼上限",
            "候选失败 / 提炼场次",
            "截断 / 提炼场次",
            "解析异常 / 提炼场次",
            "候选",
            "有效记忆",
            "Hit@K",
            "上下文充分",
        ],
        rows,
        path,
    )
