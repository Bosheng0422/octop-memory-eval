# 从进度和会话快照汇总 Markdown 报告，保留可追溯的错题案例。

"""Write a local Chinese Markdown report from a completed or running replay."""

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from memory_evals.halumem.store import DEFAULT_DATA, LABELS, load_users, session_path


def _pct(n, total):
    return f"{n / total:.1%}" if total else "—"


def _quote(value, size=500):
    text = value or ""
    text = text.strip()
    if len(text) > size:
        text = text[:size].rstrip() + "…"
    return "\n".join("> " + line for line in text.splitlines()) or "> （空）"


def _miss_example(folder, ui, si, question, path):
    grade = question["grade"]
    parts = [
        f"### 用户 {ui + 1} · 会话 {si + 1:02d} · 问题 {question['index'] + 1} · {grade['label']}",
        f"[本题所在检查点]({path})",
        "**原题**\n\n" + _quote(question["question"]),
        "**实际回答**\n\n" + _quote(question["prediction"]),
        "**参考答案**\n\n" + _quote(question["answer"]),
    ]
    if question["evidence"]:
        parts.append(
            "**数据集证据**\n\n"
            + _quote("\n".join(e["memory_content"] for e in question["evidence"]))
        )
    else:
        parts.append("本题标注的证据列表为空。")
    snippets = question["snippets"]
    if snippets:
        first = snippets[0]
        parts.append(
            f"**实际召回** · {len(snippets)} 条，以下为首条\n\n" + _quote(first["text"])
        )
        ids = ", ".join(f"`{x}`" for x in first["raw_event_ids"])
        parts.append(f"事实卡 `{first['source_id']}`，原始消息 {ids or '未记录'}。")
        quote_id = first.get("quote_event_id")
        match = re.search(r"/s(\d+)-m\d+$", quote_id or "")
        if match:
            origin = session_path(folder, ui, int(match[1]))
            events = json.loads(origin.read_text())["memory"]["raw"]["events"]
            original = next(
                (event["content"] for event in events if event["id"] == quote_id), None
            )
            if original:
                parts.append("**来源消息原文**\n\n" + _quote(original))
    else:
        parts.append("实际召回为空。")
    if grade.get("reasoning"):
        parts.append("**裁判说明**\n\n" + _quote(grade["reasoning"]))
    return "\n\n".join(parts)


def report_text(folder, data):
    # 以进度文件为会话索引，以各场 JSON 为具体答案、裁判和记忆记录的依据。
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    planned = Counter()
    counts = Counter()
    by_type = defaultdict(Counter)
    full_type_totals = None
    if data is not None and data.exists():
        dataset = load_users(data)
        full_type_totals = Counter()
        for user in manifest["users"]:
            source = dataset[user["index"]]
            if source["uuid"] != user["uuid"]:
                raise ValueError(
                    "User ID differs between the run manifest and the local dataset"
                )
            full_type_totals.update(
                q["question_type"]
                for s in source["sessions"]
                for q in s.get("questions", [])
            )
    misses = defaultdict(list)
    latest_active = {}
    episode_failures = []
    reader_models = Counter()
    extractor_models = Counter()
    config = manifest["config"]
    for user in manifest["users"]:
        ui = user["index"]
        for meta in user["sessions"]:
            si = meta["index"]
            planned.update(
                sessions=1,
                questions=meta["question_count"],
                messages=meta["message_count"],
            )
            path = session_path(folder, ui, si)
            if not path.exists():
                if meta["status"] == "complete":
                    raise ValueError(f"Missing completed checkpoint: {path}")
                continue
            session = json.loads(path.read_text(encoding="utf-8"))
            counts["completed"] += session["status"] == "complete"
            memory = session["memory"]
            if memory is not None:
                provenance = session.get("memory_provenance") or {}
                extractor_models[provenance.get("model", config["extractor"])] += 1
                counts.update(
                    written=1,
                    messages=memory["raw"]["count"],
                    candidates=len(memory["candidates"]),
                    created=len(memory["atom_changes"]["created"]),
                    updated=len(memory["atom_changes"]["updated"]),
                    episodes=len(memory.get("episodes", [])),
                )
                episode_error = (memory["extraction"].get("episodes") or {}).get(
                    "failure_reason"
                )
                if episode_error:
                    episode_failures.append(
                        f"[用户 {ui + 1} · 会话 {si + 1:02d}]({path.relative_to(folder)})"
                    )
                latest_active[ui] = memory["active_atom_count"]
            for q in session["questions"]:
                kind = by_type[q["question_type"]]
                if q["prediction"] is not None:
                    counts["predicted"] += 1
                    provenance = q.get("prediction_provenance") or {}
                    reader_models[provenance.get("model", config["reader"])] += 1
                grade = q["grade"]
                if not grade:
                    continue
                label = grade.get("label")
                if label not in LABELS:
                    counts["invalid"] += 1
                    continue
                kind[label] += 1
                counts[label] += 1
                if label != "Correct" and len(misses[label]) < 2:
                    misses[label].append((ui, si, q, path.relative_to(folder)))

    graded = sum(counts[k] for k in LABELS)
    sections = [
        "# HaluMem-Medium 评测报告",
        f"本次选中 {len(manifest['users'])} 位用户，索引 {', '.join(str(u['index']) for u in manifest['users'])}。"
        f"报告生成于 {datetime.now(UTC):%Y-%m-%d %H:%M UTC}，运行状态 `{manifest['status']}`。",
        f"已完成 **{counts['completed']} / {planned['sessions']}** 场会话，实际写入 "
        f"**{counts['messages']} / {planned['messages']}** 条消息。共 {planned['questions']} 道题，"
        f"已有 **{counts['predicted']}** 个回答，其中 **{graded}** 个取得有效裁判标签"
        f"（题目覆盖率 {_pct(graded, planned['questions'])}）。"
        f"已作答但缺少有效标签 {counts['predicted'] - graded} 个，其中无效裁判输出 {counts['invalid']} 个。",
        "## 问答成绩",
        "| 裁判标签 | 题数 | 占已有效评分题目 |\n| --- | ---: | ---: |\n"
        + "\n".join(
            f"| {label} | {counts[label]} | {_pct(counts[label], graded)} |"
            for label in LABELS
        ),
    ]
    rows = [
        "| 题型 | 计划题数 | 有效评分 | 正确 | 遗漏 | 幻觉 | 正确率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind in sorted(full_type_totals if full_type_totals is not None else by_type):
        labels = by_type[kind]
        total = sum(labels.values())
        n = full_type_totals[kind] if full_type_totals is not None else "—"
        rows.append(
            f"| {kind} | {n} | {total} | {labels['Correct']} | {labels['Omission']} | {labels['Hallucination']} | {_pct(labels['Correct'], total)} |"
        )
    sections += ["\n".join(rows), "## 记忆写入"]
    current = sum(latest_active.values()) if latest_active else "—"
    sections.append(
        f"{counts['written']} 场会话已有写入快照。共提取 {counts['candidates']} 条候选，"
        f"新增 {counts['created']} 张事实卡，已有事实卡发生 {counts['updated']} 次会话级变化。"
        f"各用户最近一次写入后仍有效的事实卡合计 {current} 张，另有 {counts['episodes']} 条情节。"
    )
    if episode_failures:
        sections.append(
            f"{len(episode_failures)} 场会话的情节提炼返回错误。各场的事实卡和问答记录可在检查点中单独查看。"
            + "、".join(episode_failures)
        )
    sections.append("## 错题样例")
    samples = [group[0] for group in misses.values() if group]
    if len(samples) == 1 and len(next(iter(misses.values()))) > 1:
        samples.append(next(iter(misses.values()))[1])
    sections.extend(_miss_example(folder, *sample) for sample in samples)
    if not samples:
        sections.append("截至这次快照，尚无带遗漏或幻觉标签的题目。")
    sections.extend(
        [
            "## 结果口径",
            f"本轮配置的裁判为 `{config['judge']}`。"
            "同一用户的历史逐场累积，每道题使用其所在会话的截止快照。正确率的分母是有效评分数；"
            "运行中的覆盖率会随检查点更新。问答成绩同时受记忆召回、回答模型和裁判影响。"
            "错题按出现顺序选取，优先展示每种错误标签的第一题。",
        ]
    )
    if reader_models or extractor_models:
        extractors = (
            "、".join(f"`{k}` {n} 场" for k, n in extractor_models.items()) or "暂无"
        )
        readers = "、".join(f"`{k}` {n} 题" for k, n in reader_models.items()) or "暂无"
        sections.append(
            f"实际提炼来源为 {extractors}。已保存回答的实际来源为 {readers}。"
        )
    operations = folder / "operations.json"
    if operations.exists():
        scored = json.loads(operations.read_text(encoding="utf-8"))
        sections.append(
            f"逐操作评分已覆盖 {scored['scored_sessions']} 场会话。[操作级分项与分母](operations.json)"
        )
    else:
        sections.append(
            "本目录尚无逐操作评分汇总。事实卡数量描述写入规模，抽取准确率和更新准确率需由逐操作评分计算。"
        )
    if (folder / "run-notes.md").is_file():
        sections.append("[本轮运行设置与续跑记录](run-notes.md)")
    return "\n\n".join(sections) + "\n"


def write_report(folder, data=DEFAULT_DATA):
    content = report_text(folder, data)
    with NamedTemporaryFile(
        dir=folder, mode="w", encoding="utf-8", delete=False
    ) as tmp:
        tmp.write(content)
    os.replace(tmp.name, folder / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Pinned local JSONL for planned counts by type",
    )
    args = parser.parse_args()
    write_report(args.run_dir, args.data)
    print(args.run_dir / "report.md")


if __name__ == "__main__":
    main()
