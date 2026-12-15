"""Abstract MemorySystem protocol shared by Octop, baselines, and competitors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class SearchHit:
    source_id: str
    layer: str
    text: str
    score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_snippet_dict(self) -> dict[str, Any]:
        if self.metadata and "source_id" in self.metadata:
            return dict(self.metadata)
        data = asdict(self)
        data.pop("metadata", None)
        return data


@dataclass
class SearchResult:
    snippets: list[SearchHit]
    rendered: str
    latency_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestResult:
    session_id: str
    trace: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)


class ExtractionUnavailable(RuntimeError):
    """Stop a run on infrastructure errors rather than score a broken endpoint."""

    def __init__(self, extraction):
        self.extraction = extraction
        super().__init__(f"Extraction failed: {extraction['failure_reason']}")


class MemorySystem(ABC):
    """Cross-system interface for isolated replay, retrieval, and diagnostics."""

    name: str = "base"

    def __enter__(self) -> MemorySystem:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release any held resources."""

    @abstractmethod
    def reset(self, unit_id: str) -> None:
        """Initialize an isolated memory store for one benchmark unit."""

    @abstractmethod
    def add_session(
        self, session_id: str, dialogue: list[dict[str, Any]]
    ) -> IngestResult:
        """Ingest one chronological dialogue session."""

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        k: int | None = None,
        thread_id: str | None = None,
        as_of: str | None = None,
    ) -> SearchResult:
        """Retrieve relevant memory context for a query without mutating history."""

    def checkpoint(self, dest: Path) -> str | None:
        """Persist a restorable snapshot of the current store and return its SHA-256."""
        return None

    def restore(self, unit_id: str, checkpoint: Path, trace: dict) -> None:
        """Open a private copy of a committed session boundary."""
        raise NotImplementedError("This system does not support session recovery")

    def manifest_info(self) -> dict[str, Any]:
        """Return sanitized system metadata for manifest.json."""
        return {"name": self.name}

    def usage_summary(self) -> dict[str, Any] | None:
        """Return accumulated extractor/system LLM usage if tracked."""
        return None
