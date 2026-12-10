# 为批量评测维护每位用户的 SQLite 记忆库，保存原话、候选、正式记忆和处理决定。

"""Persistent, session-at-a-time replay of one user's history with octop-memory."""

from __future__ import annotations

import hashlib
import json
import sys
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from octop_memory.application.runtime import MemoryRuntime
from octop_memory.core import Memory
from octop_memory.ports.llm import LLMClient
from octop_memory.service import MemoryService
from octop_memory.storage.backends.sqlite import SqliteMemoryBackend

from octop_adapter import _history

_TRACE_PREFIX = "halumem_eval/session/"
_LAST_SESSION = "halumem_eval/last_session"
EXTRACTION_BUDGET = {"short_messages": 16, "short_tokens": 2048, "long_tokens": 8192}


def _record(row) -> dict:
    data = asdict(row)
    return {
        key: value.isoformat() if isinstance(value, datetime) else value
        for key, value in data.items()
    }


def _events(session_id: str, dialogue: list[dict]) -> list[dict]:
    # 保留原话和角色，补齐稳定的事件 ID，统一时间格式再检查顺序。
    turns = []
    for index, source in enumerate(dialogue):
        if source.get("session_id", session_id) != session_id:
            raise ValueError("Dialogue includes a message from another session")
        turn = dict(source)
        turn.setdefault("id", f"{session_id}-m{index:02d}")
        turn["session_id"] = session_id
        # Native HaluMem supplies English month names and no timezone. The
        # shared adapter also accepts already-normalized ISO timestamps.
        stamp = turn.get("timestamp")
        if isinstance(stamp, str) and "," in stamp:
            turn["timestamp"] = datetime.strptime(
                stamp, "%b %d, %Y, %H:%M:%S"
            ).isoformat()
        turns.append(turn)
    events = [event for _, event in _history(turns)]
    stamps = [
        datetime.fromisoformat(e["timestamp_iso"])
        for e in events
        if "timestamp_iso" in e
    ]
    if stamps != sorted(stamps):
        raise ValueError(
            f"Dialogue turns are out of chronological order in {session_id}"
        )
    return events


class UserMemory:
    """Use a distinct SQLite file per user. Commit a session and its trace together."""

    memory_class = Memory

    def __init__(self, db_path: Path, client: LLMClient, *, namespace: str = "eval"):
        self.db_path = Path(db_path)
        self.client = client
        self.namespace = namespace

    def __enter__(self) -> UserMemory:
        self._resources = ExitStack()
        try:
            self.backend = SqliteMemoryBackend(
                namespace=self.namespace, db_path=self.db_path
            )
            self._resources.callback(self.backend.close)
            self.memory = self.memory_class(
                namespace=self.namespace, backend=self.backend
            )
            # The optional LangGraph extra opens an independent SQLite handle in 1.0.5.
            conn = getattr(getattr(self.memory, "_checkpointer", None), "conn", None)
            if conn is not None:
                self._resources.callback(conn.close)
            self.service = MemoryService(self.memory, llm=self.client)
            return self
        except BaseException:
            self._resources.close()
            raise

    def __exit__(self, *_):
        self._resources.close()

    def atoms(self, *, include_deprecated: bool = False) -> list[dict]:
        """Return all cumulative facts in insertion order, including their evidence."""
        rows = self.memory.list_atoms(
            include_deprecated=include_deprecated, limit=sys.maxsize
        )
        return [
            {**_record(a), "deprecated": a.deprecated_at is not None}
            for a in sorted(rows, key=lambda atom: (atom.created_at, atom.id))
        ]

    def ingest(self, session_id: str, dialogue: list[dict]) -> dict:
        """Capture and promote this session, or return its exact original committed trace."""
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("A nonempty session_id is required")
        events = _events(session_id, dialogue)
        payload = json.dumps(
            events, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        digest = hashlib.sha256(payload.encode()).hexdigest()
        trace_key = _TRACE_PREFIX + session_id
        # SQLite 事务包住语料写入、提炼和轨迹保存。相同输入续跑时直接取回原轨迹。
        with self.backend.transaction():
            previous = self.memory.get_meta(trace_key)
            if previous is not None:
                saved = json.loads(previous)
                if saved["input_sha256"] != digest:
                    raise ValueError(
                        f"Dialogue differs from the committed session {session_id!r}"
                    )
                return saved
            if self.memory.get_raw_events_by_ids([e["id"] for e in events]):
                raise ValueError(
                    f"Raw event ID already used before session {session_id!r}"
                )
            trace = self._capture_and_extract(session_id, events)
            trace["input_sha256"] = digest
            self.memory.set_meta(trace_key, json.dumps(trace, ensure_ascii=False))
            self.memory.set_meta(_LAST_SESSION, session_id)
            return trace

    def _capture_and_extract(self, session_id: str, events: list[dict]) -> dict:
        # Each runtime loads the persisted extraction cursor. A failed outer
        # transaction must discard any in-memory cursor advanced by the library.
        runtime = MemoryRuntime(self.memory, llm=self.client)
        before = {row["id"]: row for row in self.atoms(include_deprecated=True)}
        # 先用 Octop 的 capture() 把对话保存成原始事件。
        capture = runtime.capture(
            {
                "host": "eval",
                "session_id": session_id,
                "thread_id": session_id,
                "events": events,
            }
        )
        budget = EXTRACTION_BUDGET[
            "short_tokens"
            if len(events) <= EXTRACTION_BUDGET["short_messages"]
            else "long_tokens"
        ]
        split_events = getattr(self.client, "truncation_events", [])
        split_start = len(split_events)
        # 核心提炼和候选晋升由 Octop 实现。这个调用也会返回情节提炼的结果。
        extraction = runtime.extract(
            {
                "session_id": session_id,
                "promote": True,
                "regen_pages": False,
                "max_tokens": budget,
            }
        )
        extraction["max_tokens"] = budget
        extraction["truncation_retries"] = split_events[split_start:]
        for retry in extraction["truncation_retries"]:
            extraction["warnings"].append(
                f"{retry['key']}: token limit on {retry['input_events']} events; "
                f"split into {retry['retry_sizes']} ({retry['outcome']})"
            )
        if extraction.get("failure_reason"):
            raise RuntimeError(
                f"Extraction failed for {session_id}: {extraction['failure_reason']}"
            )
        # 从库里回读成功捕获的事件，并按输入顺序呈现。
        stored = self.memory.list_raw(session_id=session_id, limit=sys.maxsize)
        by_id = {row.id: row for row in stored}
        raw_events = []
        for event in events:
            raw = by_id.get(event["id"])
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
        candidates = sorted(
            self.memory.list_candidates(session_id=session_id, limit=sys.maxsize),
            key=lambda c: (c.created_at, c.id),
        )
        # Candidate.recommended_action 是模型建议，Journal 的 action 是实际决定。
        # A merge can refer to an existing atom without changing its fields.
        # Its journal decision preserves the candidate-to-atom edge.
        decisions = [
            decision
            for c in candidates
            for decision in self.memory.list_journal(
                target_candidate_id=c.id, limit=sys.maxsize
            )
        ]
        episodes = self.memory.list_episodes(session_id=session_id, limit=sys.maxsize)
        # 用前后快照计算本场新增和更新的 Atom。复用旧 Atom 的合并也可通过日志追踪。
        after = self.atoms(include_deprecated=True)
        changed = [a for a in after if before.get(a["id"]) != a]
        return {
            "session_id": session_id,
            "raw": {
                "submitted": len(events),
                "count": len(raw_events),
                "ids": [e["id"] for e in raw_events],
                "events": raw_events,
                "capture": capture,
            },
            "extraction": extraction,
            "candidates": [_record(c) for c in candidates],
            "atoms": changed,
            "atom_changes": {
                "created": [a["id"] for a in changed if a["id"] not in before],
                "updated": [a["id"] for a in changed if a["id"] in before],
            },
            "active_atom_count": sum(not a["deprecated"] for a in after),
            "episodes": [
                _record(e)
                for e in sorted(episodes, key=lambda e: (e.occurred_at, e.id))
            ],
            "decisions": [
                _record(d) for d in sorted(decisions, key=lambda d: (d.timestamp, d.id))
            ],
        }

    def recall(
        self, question: str, thread_id: str, *, expected_session_id: str | None = None
    ) -> dict:
        """Recall only from committed history, with an optional question-cutoff check."""
        if not thread_id:
            raise ValueError("A fresh question thread_id is required")
        return self._recall(question, thread_id, expected_session_id)

    def probe(self, question: str, *, expected_session_id: str) -> dict:
        """Query gold text without writing even the per-thread active-entity stack."""
        return self._recall(question, None, expected_session_id)

    def _recall(
        self, question: str, thread_id: str | None, expected_session_id: str | None
    ) -> dict:
        # Recall executes SQLite reads on worker threads; the runner serializes
        # each user, so no backend transaction should hold their shared lock.
        if (
            expected_session_id is not None
            and self.memory.get_meta(_LAST_SESSION) != expected_session_id
        ):
            raise ValueError(
                "The question's expected history cutoff differs from the current memory"
            )
        if (
            thread_id is not None
            and self.memory.get_meta(_TRACE_PREFIX + thread_id) is not None
        ):
            raise ValueError("The question thread_id collides with a history session")
        result = self.service.recall(
            question, thread_id=thread_id, session_id=thread_id
        )
        # 原始证据随召回明细保存在快照里，作答用的是 Octop 渲染后的 context。
        snippets = []
        for snippet in result.snippets:
            atom = self.memory.get_atom(snippet.source_id)
            if atom is None:
                raise RuntimeError(
                    f"Automatic recall returned an unknown atom {snippet.source_id!r}"
                )
            snippets.append(
                {
                    **asdict(snippet),
                    "raw_event_ids": atom.raw_event_ids,
                    "quote_event_id": atom.quote_event_id,
                    "verbatim_quote": atom.verbatim_quote,
                }
            )
        return {"context": result.rendered, "snippets": snippets}
