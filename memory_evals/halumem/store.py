# 加载整份语料，定义会话快照和运行进度的 JSON 结构。

"""On-disk HaluMem checkpoints, also consumed by the loopback dashboard."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from memory_evals.core.paths import ROOT
from memory_evals.halumem.data import DATA_SHA
from memory_evals.metrics.extraction import outcome
from memory_evals.metrics.extraction import summarize as summarize_extraction

DEFAULT_DATA = ROOT / ".cache/HaluMem-Medium.jsonl"
LABELS = ("Correct", "Omission", "Hallucination")


def load_users(path):
    # 官方 JSONL 一行是一位用户，里面包含会话、原话和评测标注。
    with Path(path).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DATA_SHA:
            raise ValueError("HaluMem-Medium SHA-256 does not match the pinned release")
        stream.seek(0)
        return [json.loads(line) for line in stream if line.strip()]


def save(path, data):
    # 先写临时文件并同步到磁盘，再替换目标文件，避免面板读到半截 JSON。
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(out.name, path)


def session_path(folder, ui, si):
    return folder / "users" / str(ui) / "sessions" / f"{si}.json"


def base_session(uuid, si, session):
    # 初始化会话快照。语料字段原样保留，模型回答、评分和召回字段留待补写。
    return {
        "index": si,
        "session_id": f"{uuid}/s{si}",
        "start_time": session["start_time"],
        "end_time": session["end_time"],
        "dialogue": session["dialogue"],
        "status": "pending",
        "memory": None,
        "memory_points": session["memory_points"],
        "is_generated_qa_session": session.get("is_generated_qa_session", False),
        "update_contexts": {},
        "questions": [
            {
                **q,
                "index": qi,
                "prediction": None,
                "grade": None,
                "snippets": [],
                "context": "",
            }
            for qi, q in enumerate(session.get("questions", []))
        ],
    }


def summarize(session):
    # 生成会话的轻量进度摘要，供面板时间线和全局统计使用。
    grades = Counter(q["grade"]["label"] for q in session["questions"] if q["grade"])
    memory = session["memory"]
    return {
        "index": session["index"],
        "start_time": session["start_time"],
        "session_id": session["session_id"],
        "status": session["status"],
        "message_count": len(session["dialogue"]),
        "question_count": len(session["questions"]),
        "answered": sum(q["prediction"] is not None for q in session["questions"]),
        "graded": sum(grades[key] for key in LABELS),
        **(
            {"source_status": session["source_status"]}
            if "source_status" in session
            else {}
        ),
        "extraction": outcome(memory["extraction"])
        if memory and memory.get("extraction")
        else None,
        "atom_count": len(memory["atom_changes"]["created"]) if memory else None,
        "grades": {key: grades[key] for key in LABELS},
    }


def metrics(users):
    rows = [s for u in users for s in u["sessions"]]
    counts = Counter()
    for row in rows:
        counts.update(row.get("extraction") or {})
    return {
        "extraction": summarize_extraction(counts),
        "session_count": len(rows),
        "completed_sessions": sum(s["status"] == "complete" for s in rows),
        "question_count": sum(s["question_count"] for s in rows),
        "answered": sum(s["answered"] for s in rows),
        "graded": sum(sum(s["grades"][label] for label in LABELS) for s in rows),
        "grades": {label: sum(s["grades"][label] for s in rows) for label in LABELS},
    }
