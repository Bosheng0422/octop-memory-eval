"""User memory adapters. Labels are kept out of the dialogue payload."""

import ast
import re
from collections import defaultdict
from datetime import datetime
from itertools import islice

from .common import (
    batches,
    case,
    csv_rows,
    json_array,
    lines,
    parquet,
    question,
    read,
    session,
)
from .dialogue import users


def halumem(root, limit):
    for uid, history in users(
        "halumem", root / "data/HaluMem/HaluMem-Medium.jsonl", limit, None
    ):
        yield case(uid, history)


def locomo(root, limit):
    for uid, history in users(
        "locomo", root / "user/LoCoMo/data/locomo10.json", limit, None
    ):
        yield case(uid, history)


def longmemeval(root, limit):
    for r in json_array(
        root / "data/longmemeval-cleaned/longmemeval_s_cleaned.json", limit
    ):
        # Original IDs contain "answer_" – never expose those to the extractor.
        ids = r["haystack_session_ids"]
        mapping = {key: f"s{i}" for i, key in enumerate(ids)}
        history = []
        for i, (sid, stamp, turns) in enumerate(
            zip(ids, r["haystack_dates"], r["haystack_sessions"], strict=True)
        ):
            start = datetime.strptime(stamp, "%Y/%m/%d (%a) %H:%M")
            history.append(
                session(
                    f"s{i}",
                    [dict(role=t["role"], content=t["content"]) for t in turns],
                    i,
                    start,
                )
            )
        abstain = r["question_id"].endswith("_abs")
        refs = [] if abstain else [mapping[s] for s in r["answer_session_ids"]]
        q = question(
            r["question_id"],
            r["question"],
            r["answer"],
            refs,
            r["question_type"],
            abstain=abstain,
            as_of=r["question_date"],
        )
        yield case(q["id"], history, [q], original_session_ids=ids)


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


def timl(root, limit):
    d = root / "user/TimlMemBench/data/timlmembench/zh/canonical"
    worlds = defaultdict(list)
    for row in lines(d / "sessions.jsonl"):
        worlds[row["world_id"]].append(row)
    for q in islice(lines(d / "questions.jsonl"), limit):
        ordered = sorted(
            worlds[q["world_id"]], key=lambda x: (x["started_at"], x["session_id"])
        )
        ids = [s["session_id"] for s in ordered]
        window = q["source_session_window"]
        lo, hi = (ids.index(window[k]) for k in ("start_session_id", "end_session_id"))
        history = []
        for s in ordered[lo : hi + 1]:
            turns = [
                dict(
                    id=t["turn_id"],
                    timestamp=t["timestamp"].split(" -> ")[0],
                    role="user",
                    content=f"{t['speaker_id']}: {t['text']}",
                )
                for t in s["turns"]
            ]
            history.append(session(s["session_id"], turns))
        probe = question(
            q["question_id"],
            q["prompt"],
            q["expected_answer"],
            [] if q["unanswerable"] else q["evidence_turn_ids"],
            q["question_type"],
            abstain=q["unanswerable"],
        )
        available = {t["id"] for s in history for t in s["dialogue"]}
        if not set(probe["evidence"]) <= available:
            # Preserve the cutoff. Never import later sessions to rescue bad labels.
            probe["unscorable"] = "outside_window"
            probe["evidence"] = []
            history[-1]["excluded"]["outside_window"] = 1
        yield case(probe["id"], history, [probe], world=q["world_id"], window=window)


def pal(root, limit):
    source = read(root / "user/PAL-Bench/data_synthesis_v2/data/input.json")
    for uid, person in islice(source.items(), limit):
        for item in person["query"]:
            history = []
            for h in sorted(person["history"], key=lambda x: x["dialogue_timestamp"]):
                if h["dialogue_timestamp"] >= item["dialogue_timestamp"]:
                    continue
                turns = [
                    dict(role="user", content=t["content"])
                    for t in h["logs"]
                    if t["timestamp"] < item["dialogue_timestamp"]
                ]
                for exchange in h["dialogue"].values():
                    turns.extend(
                        dict(role=role, content=exchange[role]["content"])
                        for role in ("user", "assistant")
                        if role in exchange
                    )
                history.append(
                    session(
                        h["sample_id"],
                        turns,
                        stamp=datetime.fromisoformat(h["dialogue_timestamp"]),
                    )
                )
            questions = [
                question(k, v["user_query"], v["requirement"], kind="implicit_need")
                for k, v in item["topics"].items()
            ]
            yield case(str(uid) + "-" + item["sample_id"], history, questions)
