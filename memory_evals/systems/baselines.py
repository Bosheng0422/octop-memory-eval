"""Baseline memory systems: No-memory (lower bound) and Full-context (upper bound)."""

from __future__ import annotations

from time import perf_counter
from typing import Any

from memory_evals.core.system import IngestResult, MemorySystem, SearchHit, SearchResult


def _minimal_trace(session_id: str, dialogue: list[dict[str, Any]]) -> dict[str, Any]:
    events = []
    for index, turn in enumerate(dialogue):
        event_id = str(turn.get("id", f"{session_id}-m{index:02d}"))
        events.append(
            {
                "id": event_id,
                "session_id": session_id,
                "role": turn.get("role", "user"),
                "timestamp": turn.get("timestamp", turn.get("timestamp_iso", "")),
                "content": turn.get("content", ""),
            }
        )
    return {
        "session_id": session_id,
        "raw": {
            "submitted": len(dialogue),
            "count": len(events),
            "ids": [e["id"] for e in events],
            "events": events,
            "capture": {"captured": len(events), "skipped": 0},
        },
        "extraction": {"warnings": []},
        "candidates": [],
        "candidates_pending": [],
        "atoms": [],
        "atom_changes": {"created": [], "updated": []},
        "active_atom_count": 0,
        "episodes": [],
        "decisions": [],
    }


class NoMemorySystem(MemorySystem):
    """Lower-bound baseline that never retrieves historical sessions."""

    name = "no-memory"

    def __init__(self) -> None:
        self._unit_id: str | None = None

    def reset(self, unit_id: str) -> None:
        self._unit_id = unit_id

    def add_session(
        self, session_id: str, dialogue: list[dict[str, Any]]
    ) -> IngestResult:
        return IngestResult(
            session_id=session_id, trace=_minimal_trace(session_id, dialogue)
        )

    def search(
        self,
        query: str,
        *,
        k: int | None = None,
        thread_id: str | None = None,
        as_of: str | None = None,
    ) -> SearchResult:
        start = perf_counter()
        elapsed = round((perf_counter() - start) * 1000, 3)
        return SearchResult(snippets=[], rendered="", latency_ms=elapsed)


class FullContextSystem(MemorySystem):
    """Upper-bound & judge-calibration baseline concatenating full raw history."""

    name = "full-context"

    def __init__(self, *, max_chars: int | None = None) -> None:
        if max_chars is not None and max_chars <= 0:
            raise ValueError("max_chars must be positive when provided")
        self.max_chars = max_chars
        self._sessions: list[tuple[str, str, list[tuple[str, str]]]] = []

    def reset(self, unit_id: str) -> None:
        self._sessions = []

    def add_session(
        self, session_id: str, dialogue: list[dict[str, Any]]
    ) -> IngestResult:
        trace = _minimal_trace(session_id, dialogue)
        lines = [f"[session {session_id}]"]
        event_lines: list[tuple[str, str]] = []
        for event in trace["raw"]["events"]:
            stamp = f" ({event['timestamp']})" if event["timestamp"] else ""
            line = f"{event['role']}{stamp}: {event['content']}"
            lines.append(line)
            event_lines.append((event["id"], line))
        self._sessions.append((session_id, "\n".join(lines), event_lines))
        return IngestResult(session_id=session_id, trace=trace)

    def search(
        self,
        query: str,
        *,
        k: int | None = None,
        thread_id: str | None = None,
        as_of: str | None = None,
    ) -> SearchResult:
        start = perf_counter()
        selected: list[tuple[str, str, list[tuple[str, str]]]] = []
        if self.max_chars is None:
            selected = list(self._sessions)
        else:
            remaining = self.max_chars
            # Keep the most recent sessions if bounded by max_chars.
            for sid, block, event_lines in reversed(self._sessions):
                if len(block) <= remaining:
                    selected.append((sid, block, event_lines))
                    remaining -= len(block) + 2
                elif not selected:
                    selected.append((sid, block[-remaining:], event_lines))
                    break
                else:
                    break
            selected.reverse()

        rendered = "\n\n".join(block for _, block, _ in selected)
        hits = [
            SearchHit(source_id=eid, layer="raw", text=line)
            for _, _, event_lines in selected
            for eid, line in event_lines
            if line in rendered
        ]
        elapsed = round((perf_counter() - start) * 1000, 3)
        return SearchResult(snippets=hits, rendered=rendered, latency_ms=elapsed)

    def manifest_info(self) -> dict[str, Any]:
        return {"name": self.name, "max_chars": self.max_chars}
