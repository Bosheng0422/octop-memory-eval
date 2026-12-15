"""locomo dialogue history and held-out annotations."""

import json
import re
from collections import Counter
from datetime import datetime, timedelta

from .common import case


def sessions(person, limit):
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


def raw_users(path, limit_users, limit_sessions):
    with path.open(encoding="utf-8") as stream:
        for row in json.load(stream)[:limit_users]:
            yield row["sample_id"], sessions(row, limit_sessions)


def load(root, limit):
    path = root / "user/LoCoMo/data/locomo10.json"
    for uid, history in raw_users(path, limit, None):
        yield case(uid, history)
