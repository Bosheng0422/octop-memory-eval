"""Compatibility imports for the original diagnostic API."""

from evaluators.scoring import assess, assess_questions, refs, score, visible
from metrics.coverage import aggregate, binary, fraction, summarize

__all__ = [
    "assess",
    "assess_questions",
    "refs",
    "score",
    "visible",
    "aggregate",
    "binary",
    "fraction",
    "summarize",
]
