"""SQLite copy at the exact pre-query boundary, including any WAL data."""

import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from octop_memory.ports.llm import NoopLLMClient

from datasets.prepare import digest, dump
from session_memory import UserMemory


def checkpoint(user, out, index):
    folder = out / "checkpoints"
    folder.mkdir(exist_ok=True)
    target = folder / f"{index}.sqlite"
    with (
        closing(sqlite3.connect(user.db_path)) as source,
        closing(sqlite3.connect(target)) as copy,
    ):
        source.backup(copy)
    return digest(target)


def recall_again(source, out, k, recall):
    info = json.loads((source / "manifest.json").read_text())
    if not info.get("checkpoints"):
        raise ValueError("Replay first with --checkpoints")
    out.mkdir(parents=True, exist_ok=False)
    n = 0
    with (
        (source / "replay.jsonl").open() as rows,
        (out / "replay.jsonl").open("x") as stream,
    ):
        for index, row in enumerate(map(json.loads, rows)):
            if row["questions"]:
                path = source / "checkpoints" / f"{index}.sqlite"
                if digest(path) != row["checkpoint_sha256"]:
                    raise ValueError("Checkpoint hash mismatch")
                with TemporaryDirectory() as temp:
                    db = Path(temp) / "work.sqlite"
                    shutil.copyfile(path, db)
                    with UserMemory(db, NoopLLMClient()) as user:
                        row["questions"] = [
                            recall(
                                user,
                                {
                                    a: b
                                    for a, b in q.items()
                                    if a not in {"snippets", "rendered", "latency_ms"}
                                },
                                k,
                            )
                            for q in row["questions"]
                        ]
                row.pop("checkpoint_sha256")
            print(json.dumps(row, ensure_ascii=False), file=stream)
            n += 1
    if n != info["sessions"]:
        raise ValueError("Incomplete replay")
    dump(
        out / "manifest.json",
        {
            **info,
            "k": k,
            "checkpoints": False,
            "recalled_from": digest(source / "manifest.json"),
        },
    )
