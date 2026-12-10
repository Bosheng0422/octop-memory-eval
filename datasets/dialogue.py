"""Translate annotations separately from the events submitted to Octop."""

import json
import re
from collections import Counter
from datetime import datetime, timedelta
from itertools import islice


def halumem(person, limit):
    sessions = person["sessions"][:limit]
    for index, session in enumerate(sessions):
        questions = []
        for i, q in enumerate(session.get("questions", [])):
            questions.append(
                dict(
                    id=f"s{index}-q{i}",
                    question=q["question"],
                    kind=q["question_type"],
                    answer=q["answer"],
                    evidence=list(
                        dict.fromkeys(e["memory_content"] for e in q["evidence"])
                    ),
                )
            )
        yield dict(
            id=f"s{index}",
            dialogue=[
                dict(
                    id=f"s{index}-m{j:02d}",
                    role=t["role"],
                    content=t["content"],
                    timestamp=t["timestamp"],
                )
                for j, t in enumerate(session["dialogue"])
            ],
            points=session["memory_points"],
            questions=questions,
            excluded={},
        )


def locomo(person, limit):
    conversation = person["conversation"]
    keys = sorted(
        (k for k in conversation if re.fullmatch(r"session_\d+", k)),
        key=lambda k: int(k.split("_")[1]),
    )
    known = {t["dia_id"] for k in keys for t in conversation[k]}
    selected = keys[:limit]
    seen = set()
    for k in selected:
        stamp = datetime.strptime(
            conversation[k + "_date_time"], "%I:%M %p on %d %B, %Y"
        )
        dialogue = []
        for j, t in enumerate(conversation[k]):
            event_id = t["dia_id"]
            seen.add(event_id)
            # Both speakers are people. Preserve the speaker and text, never feed QA.
            dialogue.append(
                dict(
                    id=event_id,
                    role="user",
                    content=f"{t['speaker']}: {t['text']}",
                    timestamp=(stamp + timedelta(seconds=j)).isoformat(),
                )
            )
        questions = []
        excluded = Counter()
        if k == selected[-1]:
            for i, q in enumerate(person["qa"]):
                refs = list(dict.fromkeys(q["evidence"]))
                if q["category"] == 5:
                    excluded["adversarial"] += 1
                elif not refs or not set(refs) <= known:
                    excluded["missing_or_invalid_evidence"] += 1
                elif not set(refs) <= seen:
                    excluded["outside_prefix"] += 1
                else:
                    questions.append(
                        dict(
                            id=f"q{i}",
                            question=q["question"],
                            answer=q["answer"],
                            kind=q["category"],
                            evidence=refs,
                        )
                    )
        yield dict(
            id=k,
            dialogue=dialogue,
            questions=questions,
            points=[],
            excluded=dict(excluded),
        )


def users(dataset, path, limit_users, limit_sessions):
    with path.open(encoding="utf-8") as stream:
        if dataset == "halumem":
            for row in islice(map(json.loads, stream), limit_users):
                yield row["uuid"], halumem(row, limit_sessions)
        elif dataset == "locomo":
            for row in json.load(stream)[:limit_users]:
                yield row["sample_id"], locomo(row, limit_sessions)
        else:
            raise ValueError(dataset)
