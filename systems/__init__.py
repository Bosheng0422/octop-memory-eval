"""Unified MemorySystem adapters for Octop, baselines, and future competitors."""

from .baselines import FullContextSystem, NoMemorySystem
from .base import IngestResult, MemorySystem, SearchHit, SearchResult
from .octop import OctopMemorySystem
from .registry import create_system, list_systems

__all__ = [
    "FullContextSystem",
    "IngestResult",
    "MemorySystem",
    "NoMemorySystem",
    "OctopMemorySystem",
    "SearchHit",
    "SearchResult",
    "create_system",
    "list_systems",
]
