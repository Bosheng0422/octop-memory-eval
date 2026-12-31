"""Factory for registered MemorySystem implementations."""

from __future__ import annotations

from typing import Any

from memory_evals.core.system import MemorySystem

from .baselines import FullContextSystem, NoMemorySystem

_PLANNED_COMPETITORS = {"memos", "tencentdb", "mem0"}


def list_systems() -> tuple[str, ...]:
    return ("octop", "no-memory", "full-context")


def create_system(name: str, *, extractor: Any = None, **kwargs: Any) -> MemorySystem:
    key = name.strip().lower()
    if key == "octop":
        from .octop.adapter import OctopMemorySystem

        if extractor is None:
            raise ValueError("OctopMemorySystem requires an extractor LLM client")
        octop_kwargs = {
            k: kwargs[k]
            for k in ("work_dir", "recall_mode", "search_corpus", "namespace")
            if k in kwargs and kwargs[k] is not None
        }
        return OctopMemorySystem(extractor, **octop_kwargs)
    if key == "no-memory":
        return NoMemorySystem()
    if key == "full-context":
        return FullContextSystem(max_chars=kwargs.get("max_chars"))
    if key in _PLANNED_COMPETITORS:
        raise ValueError(
            f"System {key!r} has no live adapter; import ranked evidence with "
            f"memory-evals evidence --predictions, or choose from {', '.join(list_systems())}"
        )
    raise ValueError(
        f"Unknown memory system {name!r}; choose from {', '.join(list_systems())}"
    )
