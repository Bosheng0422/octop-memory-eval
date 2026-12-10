"""Octop-memory adapter preserving full write traces and checkpoint support."""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import octop_memory

from providers.metering import MeteredLLMClient
from runner.ingest import ReplayMemory
from session_memory import EXTRACTION_BUDGET

from .base import IngestResult, MemorySystem, SearchHit, SearchResult


def _detect_octop_commit() -> str | None:
    package_path = Path(octop_memory.__file__).resolve()
    for parent in package_path.parents:
        if (parent / ".git").exists():
            try:
                res = subprocess.run(
                    ["git", "-C", str(parent), "rev-parse", "--short", "HEAD"],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=2,
                )
                commit = res.stdout.strip()
                return commit or None
            except (OSError, subprocess.SubprocessError):
                return None
    return None


class OctopMemorySystem(MemorySystem):
    """Adapter around ReplayMemory supporting both recall() and search() modes."""

    name = "octop"

    def __init__(
        self,
        client: Any,
        *,
        work_dir: Path | None = None,
        recall_mode: str = "recall",
        search_corpus: str = "all",
        namespace: str = "eval",
    ) -> None:
        if recall_mode not in {"recall", "search"}:
            raise ValueError(
                f"Unsupported Octop recall_mode {recall_mode!r}; use 'recall' or 'search'"
            )
        self.client = client
        self._work_dir = Path(work_dir) if work_dir is not None else None
        self._temp_dir: TemporaryDirectory[str] | None = None
        self.recall_mode = recall_mode
        self.search_corpus = search_corpus
        self.namespace = namespace
        self._user: ReplayMemory | None = None
        self._unit_index = 0

    def _root_dir(self) -> Path:
        if self._work_dir is not None:
            self._work_dir.mkdir(parents=True, exist_ok=True)
            return self._work_dir
        if self._temp_dir is None:
            self._temp_dir = TemporaryDirectory(prefix="octop-sys-")
        return Path(self._temp_dir.name)

    def _close_user(self) -> None:
        if self._user is not None:
            self._user.__exit__(None, None, None)
            self._user = None

    def close(self) -> None:
        self._close_user()
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def reset(self, unit_id: str) -> None:
        self._close_user()
        root = self._root_dir()
        db_path = root / f"unit-{self._unit_index}.sqlite"
        self._unit_index += 1
        if db_path.exists():
            db_path.unlink()
        user = ReplayMemory(db_path, self.client, namespace=self.namespace)
        user.__enter__()
        self._user = user

    def _require_user(self) -> ReplayMemory:
        if self._user is None:
            raise RuntimeError("Call reset(unit_id) before using OctopMemorySystem")
        return self._user

    def add_session(
        self, session_id: str, dialogue: list[dict[str, Any]]
    ) -> IngestResult:
        user = self._require_user()
        trace = user.ingest(session_id, dialogue)
        return IngestResult(session_id=session_id, trace=trace)

    def search(
        self,
        query: str,
        *,
        k: int = 5,
        thread_id: str | None = None,
        as_of: str | None = None,
    ) -> SearchResult:
        user = self._require_user()
        thread = thread_id or "probe"
        start = perf_counter()
        if self.recall_mode == "recall":
            result = user.service.recall(
                query, thread_id=thread, session_id=thread, limit=k
            )
            elapsed = round((perf_counter() - start) * 1000, 3)
            hits = [
                SearchHit(
                    source_id=s.source_id,
                    layer=s.layer,
                    text=s.text,
                    score=getattr(s, "score", None),
                    metadata=asdict(s),
                )
                for s in result.snippets
            ]
            return SearchResult(
                snippets=hits, rendered=result.rendered, latency_ms=elapsed
            )

        payload = user.service.search(
            query, max_results=k, corpus=self.search_corpus, thread_id=thread
        )
        elapsed = round((perf_counter() - start) * 1000, 3)
        raw_hits = payload.get("hits", [])
        hits = []
        lines = []
        for hit in raw_hits:
            text = str(hit.get("snippet", ""))
            source_id = str(hit.get("source_id", ""))
            layer = str(hit.get("layer", ""))
            meta = {
                "source_id": source_id,
                "layer": layer,
                "text": text,
                "score": hit.get("score"),
                "path": hit.get("path"),
                "role_hint": hit.get("role_hint"),
                "occurred_at": hit.get("occurred_at"),
            }
            hits.append(
                SearchHit(
                    source_id=source_id,
                    layer=layer,
                    text=text,
                    score=hit.get("score"),
                    metadata=meta,
                )
            )
            if text.strip():
                lines.append(f"- {text}")
        rendered = "[memory]\n" + "\n".join(lines) + "\n[/memory]" if lines else ""
        return SearchResult(
            snippets=hits,
            rendered=rendered,
            latency_ms=elapsed,
            metadata={
                "total": payload.get("total"),
                "empty_reason": payload.get("empty_reason"),
            },
        )

    def checkpoint(self, dest: Path) -> str | None:
        user = self._require_user()
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        with (
            closing(sqlite3.connect(user.db_path)) as source,
            closing(sqlite3.connect(tmp)) as copy,
        ):
            source.backup(copy)
        shutil.move(tmp, dest)
        with dest.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def manifest_info(self) -> dict[str, Any]:
        inner = getattr(self.client, "_inner", self.client)
        endpoint_id = (
            getattr(self.client, "endpoint_id", None)
            if hasattr(type(inner), "call_llm")
            else None
        )
        info: dict[str, Any] = {
            "name": self.name,
            "octop_memory": version("octop-memory"),
            "octop_memory_commit": _detect_octop_commit(),
            "recall_mode": self.recall_mode,
            "backend": "sqlite",
            "extraction_budget": EXTRACTION_BUDGET,
            "extractor": getattr(self.client, "model", None),
            "decoder": type(inner).__name__,
            "endpoint_id": endpoint_id,
        }
        if self.recall_mode == "search":
            info["search_corpus"] = self.search_corpus
        return info

    def usage_summary(self) -> dict[str, Any] | None:
        if isinstance(self.client, MeteredLLMClient):
            return self.client.usage_summary()
        return None
