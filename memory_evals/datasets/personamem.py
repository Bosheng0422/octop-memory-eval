"""PersonaMem shared prefixes and v2 per-question chat files."""

import ast
import re
from itertools import islice

from .common import (
    batches,
    case,
    csv_rows,
    lines,
    question,
    read,
)

# The V1 system messages are free-form biographies, including preferences and
# spoilers. Only pass explicitly stated demographics to the reader (§4.1).
# Never send a biography or an answer choice to the memory backend.
LEGACY_SHA256 = "bdf37857567eafcc57559e36a61b7649412ffd53edad394b498ec7a3a5f1096b"


def basic_profile(history):
    text = next((t["content"] for t in history if t["role"] == "system"), "")
    text = text.removeprefix("Current user persona: ").strip()
    fields = {}
    patterns = {
        "name": r"^(?:Name: |Meet |Her name is )([\w.'\" -]{1,60}?)(?=\s*(?:,|\n|$))",
        "age": r"\b(\d{1,3})-year-old\b",
        "birth_year": r"\bborn in (\d{4})\b",
        "gender": r"\b(transgender (?:male|female)|non-binary|female|male|woman|man)\b",
        "racial_identity": r"\b(Pacific Islander|mixed race|South Asian|Indigenous|African American|Hispanic|Asian|White)\b",
        "occupation": (
            r"\b(software engineer|industry professional|entrepreneur|evolutionary biologist|"
            r"graphic design student|college athlete|sustainability consultant|"
            r"university history professor|financial advisor|pharmaceutical chemist|"
            r"insurance executive|Muay Thai fighter|rapper|science journalist|editor)\b"
        ),
    }
    for key, pattern in patterns.items():
        if match := re.search(pattern, text, re.IGNORECASE):
            fields[key] = match[1].strip()
    return fields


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
            correct_answer=row["correct_answer"],
            basic_profile=basic_profile(full[:end]),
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
