"""PAL-Bench history strictly preceding each query."""

from datetime import datetime
from itertools import islice

from .common import (
    case,
    question,
    read,
    session,
)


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
