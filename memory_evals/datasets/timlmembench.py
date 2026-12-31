"""TiMLMemBench chronological windows and turn references."""

from collections import defaultdict
from itertools import islice

from .common import (
    case,
    lines,
    question,
    session,
)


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
