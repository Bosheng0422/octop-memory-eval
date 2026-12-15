"""PersonaMem shared prefixes and v2 per-question chat files."""

import ast
from itertools import islice

from .common import (
    batches,
    case,
    csv_rows,
    lines,
    question,
    read,
)


def personamem(root, limit):
    d = root / "data/PersonaMem-v1"
    histories = {}
    for block in lines(d / "shared_contexts_32k.jsonl"):
        histories.update(block)
    for row in islice(csv_rows(d / "questions_32k.csv"), limit):
        full = histories[row["shared_context_id"]]
        end = int(row["end_index_in_shared_context"])
        if not 0 < end <= len(full):
            raise ValueError("Invalid PersonaMem cutoff")
        options = ast.literal_eval(row["all_options"])
        (answer,) = [v for v in options if v.strip().startswith(row["correct_answer"])]
        q = question(
            row["question_id"],
            row["user_question_or_message"],
            answer.removeprefix(row["correct_answer"]).strip(),
            kind=row["question_type"],
            options=options,
        )
        yield case(
            q["id"],
            batches(t for t in full[:end] if t["role"] in ("user", "assistant")),
            [q],
            end_exclusive=end,
            persona=row["persona_id"],
        )


def personamem_v2(root, limit):
    d = root / "data/PersonaMem-v2"
    for i, row in enumerate(
        islice(csv_rows(d / "benchmark/text/benchmark.csv"), limit)
    ):
        p = (d / row["chat_history_32k_link"]).resolve()
        if not p.is_relative_to((d / "data/chat_history_32k").resolve()):
            raise ValueError("Unexpected PersonaMem history path")
        history = read(p)["chat_history"]
        prompt = ast.literal_eval(row["user_query"])["content"]
        q = question(
            f"q{i}",
            prompt,
            row["correct_answer"],
            kind=row["pref_type"],
            preference=row["preference"],
        )
        yield case(
            f"{row['persona_id']}-{i}",
            batches(t for t in history if t["role"] in ("user", "assistant")),
            [q],
        )
