"""halumem dialogue history and held-out annotations."""

import json
from itertools import islice

from .common import case


def sessions(person, limit):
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


def raw_users(path, limit_users, limit_sessions):
    with path.open(encoding="utf-8") as stream:
        for row in islice(map(json.loads, stream), limit_users):
            yield row["uuid"], sessions(row, limit_sessions)


def load(root, limit):
    path = root / "data/HaluMem/HaluMem-Medium.jsonl"
    for uid, history in raw_users(path, limit, None):
        yield case(uid, history)
