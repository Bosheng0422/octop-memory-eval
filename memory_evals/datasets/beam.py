"""BEAM chat blocks and turn-level probes."""

import ast
import re

from .common import (
    case,
    parquet,
    question,
    session,
)


def flatten(value):
    if isinstance(value, dict):
        for part in value.values():
            yield from flatten(part)
    elif isinstance(value, list):
        for part in value:
            yield from flatten(part)
    elif value is not None:
        yield str(value)


def beam(root, limit):
    path = root / "data/BEAM/data/100K-00000-of-00001.parquet"
    for r in parquet(path, "conversation_id,chat,probing_questions", limit):
        history = []
        for i, block in enumerate(r["chat"]):
            turns = [
                dict(
                    id=str(t["id"]),
                    role=t["role"],
                    content=re.sub(r"\s*->->\s*[\d, ]+$", "", t["content"]),
                )
                for t in block
            ]
            history.append(session(f"s{i}", turns, i))
        qs = []
        for kind, items in ast.literal_eval(r["probing_questions"]).items():
            for item in items:
                answer = next(
                    (
                        item[k]
                        for k in (
                            "answer",
                            "ideal_answer",
                            "ideal_summary",
                            "expected_compliance",
                            "ideal_response",
                        )
                        if k in item
                    ),
                    None,
                )
                qs.append(
                    question(
                        f"q{len(qs)}",
                        item["question"],
                        answer,
                        flatten(item.get("source_chat_ids")),
                        kind,
                        abstain=kind == "abstention",
                    )
                )
        yield case(r["conversation_id"], history, qs)
