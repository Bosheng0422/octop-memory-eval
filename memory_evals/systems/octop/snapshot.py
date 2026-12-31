"""Save a consistent SQLite snapshot and query an isolated copy without extraction."""

import shutil
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from octop_memory.ports.llm import NoopLLMClient

from memory_evals.core.files import digest

from .ingest import UserMemory


def save_checkpoint(db_path: Path, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with (
        closing(sqlite3.connect(db_path)) as source,
        closing(sqlite3.connect(tmp)) as copy,
    ):
        source.backup(copy)
    shutil.move(tmp, dest)
    return digest(dest)


def _recall(user, q, k):
    thread = "probe-" + q["id"]
    start = perf_counter()
    result = user.service.recall(
        q["question"],
        thread_id=thread,
        session_id=thread,
        **({} if k is None else {"limit": k}),
    )
    return dict(
        **q,
        latency_ms=round((perf_counter() - start) * 1000, 3),
        snippets=[asdict(s) for s in result.snippets],
        rendered=result.rendered,
    )


def query_checkpoint(path: Path, questions: list[dict], k: int | None) -> list[dict]:
    # Recall may update thread state, so never open the original snapshot for writing.
    with TemporaryDirectory() as temp:
        db = Path(temp) / "work.sqlite"
        shutil.copyfile(path, db)
        with UserMemory(db, NoopLLMClient()) as user:
            return [_recall(user, q, k) for q in questions]
