"""Replayable training history and test probes."""

from collections import defaultdict
from itertools import islice

from .common import case, parquet, question, read, session


def state(root, limit):
    base = root / "experience/STATE-Bench"
    for d in sorted((base / "state_bench/domains").glob("*/splits/train_test.json")):
        split = read(d)["splits"]
        if set(split["train"]) & set(split["test"]):
            raise ValueError("Overlapping STATE splits")
        domain = d.parents[1]
        history = []
        for i, key in enumerate(split["train"]):
            conv = read(
                base
                / "datasets/train_task_trajectories"
                / domain.name
                / (key + ".json")
            )["conversation"]
            turns = [
                dict(role=t["role"], content=t.get("content"))
                for t in conv
                if t["role"] in ("user", "assistant")
            ]
            history.append(session(f"train{i}", turns, i))
        qs = []
        for key in islice(split["test"], limit):
            r = read(domain / "tasks" / (key + ".json"))
            qs.append(question(key, r["opening_message"], kind=domain.name))
        yield case(domain.name, history, qs)


def swe(root, limit):
    base = root / "data/SWEContextBench/data"

    def table(name, columns):
        return parquet(base / f"SWEContextBench_{name}.parquet", columns)

    targets = list(table("Related_Lite", "instance_id,problem_statement"))
    exclude = {t["instance_id"] for t in targets}
    history = []
    for row in sorted(
        table("Lite_Experience", "instance_id,created_at,problem_statement"),
        key=lambda t: (str(t["created_at"]), t["instance_id"]),
    ):
        key = row["instance_id"]
        if key not in exclude and row["problem_statement"]:
            history.append(
                session(
                    key,
                    [dict(role="user", content=row["problem_statement"], id=key)],
                    len(history),
                )
            )
    allowed = {s["id"] for s in history}
    refs = defaultdict(set)
    for r in table("Relationship", "related_instance_id,experience_instance_id"):
        refs[r["related_instance_id"]].add(r["experience_instance_id"])
    queries = {}
    for t in targets:
        key = t["instance_id"]
        if refs[key] and refs[key] <= allowed and t["problem_statement"]:
            queries[key] = question(
                key,
                t["problem_statement"],
                refs=sorted(refs[key]),
                kind="related_issue",
            )
    yield case(
        "lite",
        history,
        islice(queries.values(), limit),
        excluded_target_rows=len(targets) - len(queries),
    )
