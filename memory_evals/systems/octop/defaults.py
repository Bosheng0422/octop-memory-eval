"""Describe the installed library's defaults for reports. Never inject them into extract()."""

from inspect import signature

from octop_memory.application import config
from octop_memory.pipeline import extractor
from octop_memory.ports import llm
from octop_memory.service import MemoryService


def recall_limit(mode="recall"):
    method, key = (
        (MemoryService.recall, "limit")
        if mode == "recall"
        else (MemoryService.search, "max_results")
    )
    return signature(method).parameters[key].default


def extraction_budget():
    configured = config.DEFAULT_EXTRACTION_CFG["max_tokens"]
    adaptive = configured in (None, "auto") and getattr(
        MemoryService, "supports_adaptive_extraction", False
    )
    return {
        "source": "octop-memory",
        **(
            {"mode": "auto", "seed_tokens": llm.DEFAULT_EXTRACT_MAX_TOKENS}
            if adaptive
            else {}
        ),
        "max_tokens": None
        if adaptive
        else (llm.DEFAULT_EXTRACT_MAX_TOKENS if configured is None else configured),
        "max_events_per_batch": extractor.DEFAULT_MAX_EVENTS_PER_BATCH,
        "max_chars_per_batch": extractor.DEFAULT_MAX_CHARS_PER_BATCH,
    }


def native_defaults():
    """Snapshot the policy without copying provider credentials or host configuration."""
    return {
        "extraction": dict(config.DEFAULT_EXTRACTION_CFG),
        **(
            {"reasoning": dict(llm.DEFAULT_REASONING)}
            if hasattr(llm, "DEFAULT_REASONING")
            else {}
        ),
        "capture": dict(config.DEFAULT_CAPTURE_CFG),
        "privacy": dict(config.DEFAULT_PRIVACY_CFG),
        "recall": dict(config.DEFAULT_RECALL_CFG),
        "recall_limit": recall_limit(),
        "extraction_budget": extraction_budget(),
    }
