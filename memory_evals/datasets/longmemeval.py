"""LongMemEval-S session labels and V2 trajectory histories."""

from datetime import datetime
from itertools import islice

from .common import (
    case,
    json_array,
    lines,
    question,
    read,
    session,
)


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


def trajectory_turns(t):
    turns = [dict(role="user", content=t["goal"])]
    for state in t["states"]:
        if state["action"]:
            turns.append(dict(role="assistant", content=str(state["action"])))
        if state["accessibility_tree"]:
            turns.append(dict(role="user", content=state["accessibility_tree"]))
    return turns


def longmemeval_v2(root, limit):
    # Materialize each history only once, even if hundreds of queries share it.
    d = root / "data/longmemeval-v2"
    stacks = read(d / "haystacks/lme_v2_small.json")
    for q in islice((q for q in lines(d / "questions.jsonl") if not q["image"]), limit):
        yield dict(
            user=q["id"],
            trajectory_ids=stacks[q["id"]],
            probe=question(
                q["id"], q["question"], q["answer"], kind=q["question_type"]
            ),
        )
