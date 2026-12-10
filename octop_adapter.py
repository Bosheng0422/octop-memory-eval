# 将对话字段转换成 Octop 原始事件，也提供单题演示的临时库适配。

"""Replay conversation history through octop-memory and trace automatic prompt recall."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

from octop_memory.application.runtime import MemoryRuntime
from octop_memory.core import Memory
from octop_memory.ports.llm import LLMClient
from octop_memory.service import MemoryService
from octop_memory.storage.backends.sqlite import SqliteMemoryBackend


def _history(dialogue: list[dict]) -> list[tuple[str, dict]]:
    """Convert user/assistant messages into the host's raw capture format."""
    history = []
    seen_ids = set()
    for index, turn in enumerate(dialogue, 1):
        role = turn["role"]
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported role at turn {index}: {role!r}")
        content = turn["content"]
        if not isinstance(content, str):
            raise ValueError(f"Expected text content at turn {index}")
        event_id = str(turn.get("id", f"turn-{index}"))
        if not event_id or event_id in seen_ids:
            raise ValueError(
                f"Empty or duplicate turn id at turn {index}: {event_id!r}"
            )
        seen_ids.add(event_id)
        event = {"id": event_id, "event_type": f"{role}_message", "content": content}
        stamp = turn.get("timestamp", turn.get("timestamp_iso"))
        if stamp is not None:
            value = datetime.fromisoformat(stamp)
            if value.tzinfo is None:
                value = value.replace(tzinfo=UTC)
            event["timestamp_iso"] = value.astimezone(UTC).isoformat()
        history.append((str(turn.get("session_id", "history")), event))
    return history


def run_memory(dialogue: list[dict], question: str, client: LLMClient) -> dict:
    """Capture and distill history in session order, then recall in a fresh thread.

    Turns take role, content and optional id, session_id and ISO timestamp.
    Only the returned context goes to the answer model. Other fields are traces.
    """
    history = _history(dialogue)
    session_ids = {sid for sid, _ in history}
    query_session = "evaluation-question"
    while query_session in session_ids:
        query_session += "-new"

    with ExitStack() as resources:
        # 单题演示使用临时数据库，离开上下文时关闭句柄并清理数据库文件。
        temp_dir = resources.enter_context(TemporaryDirectory(prefix="octop-eval-"))
        backend = SqliteMemoryBackend(
            namespace="eval", db_path=Path(temp_dir) / "memory.sqlite"
        )
        resources.callback(backend.close)
        memory = Memory(namespace="eval", backend=backend)
        # With its optional LangGraph extra, 1.0.5 eagerly opens a second SQLite
        # connection and exposes no public shutdown method for it.
        checkpoint_conn = getattr(getattr(memory, "_checkpointer", None), "conn", None)
        if checkpoint_conn is not None:
            resources.callback(checkpoint_conn.close)

        runtime = MemoryRuntime(memory, llm=client)
        capture = []
        extractions = []
        for session_id, turns in groupby(history, key=lambda item: item[0]):
            # 同一场先保存原话，再调用 Octop 提炼和晋升。
            events = [event for _, event in turns]
            stats = runtime.capture(
                {
                    "host": "eval",
                    "session_id": session_id,
                    "thread_id": session_id,
                    "events": events,
                }
            )
            capture.append(
                {"session_id": session_id, "submitted": len(events), **stats}
            )
            extraction = runtime.extract(
                {"session_id": session_id, "promote": True, "regen_pages": False}
            )
            if extraction.get("failure_reason"):
                raise RuntimeError(
                    f"Extraction failed for {session_id}: {extraction['failure_reason']}"
                )
            extractions.append(extraction)

        recall = MemoryService(memory).recall(
            question, thread_id=query_session, session_id=query_session
        )
        # 以下只组装可检查的轨迹，保留召回片段、正式记忆与原始证据的 ID 关联。
        events_by_id = {
            raw.id: raw for raw in memory.list_raw(limit=max(1, len(history)))
        }
        raw_events = []
        for _, event in history:
            raw = events_by_id.get(event["id"])
            if raw is not None:
                raw_events.append(
                    {
                        "id": raw.id,
                        "session_id": raw.session_id,
                        "role": raw.event_type.removesuffix("_message"),
                        "timestamp": raw.timestamp.isoformat(),
                        "content": raw.content,
                    }
                )
        # An extraction pass may emit multiple candidates per source message.
        fact_limit = max(1, sum(report["candidates"] for report in extractions))
        candidates = [
            {
                "id": c.id,
                "session_id": c.session_id,
                "status": c.status,
                "assertion": c.assertion,
                "subject": c.subject_name,
                "raw_event_ids": c.raw_event_ids,
                "quote_event_id": c.quote_event_id,
                "verbatim_quote": c.verbatim_quote,
            }
            for c in memory.list_candidates(limit=fact_limit)
        ]
        atoms = [
            {
                "id": a.id,
                "candidate_id": a.candidate_id,
                "assertion": a.assertion,
                "raw_event_ids": a.raw_event_ids,
                "quote_event_id": a.quote_event_id,
                "verbatim_quote": a.verbatim_quote,
                "deprecated": a.deprecated_at is not None,
                "superseded_by": a.superseded_by,
            }
            for a in memory.list_atoms(include_deprecated=True, limit=fact_limit)
        ]
        evidence = {atom["id"]: atom["raw_event_ids"] for atom in atoms}
        snippets = [
            {**asdict(s), "raw_event_ids": evidence[s.source_id]}
            for s in recall.snippets
        ]
        return {
            "raw": {
                "submitted": len(history),
                "count": len(raw_events),
                "ids": [e["id"] for e in raw_events],
                "events": raw_events,
                "capture": capture,
            },
            "candidates": candidates,
            "atoms": atoms,
            "extractions": extractions,
            "snippets": snippets,
            "context": recall.rendered,
        }
