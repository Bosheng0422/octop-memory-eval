"""Backward-compatible exports from evaluators.judge."""

from evaluators.judge import SCHEMA, SUPPORT_SCHEMA, Judge, batches, support

__all__ = ["Judge", "SCHEMA", "SUPPORT_SCHEMA", "support", "batches"]
