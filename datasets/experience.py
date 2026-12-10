"""Experience adapters. Never manufacture a successful trace from a target task."""

import hashlib
from collections import defaultdict
from itertools import islice

from .common import case, lines, parquet, question, read, session, task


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


def evoagent(root, limit):
    directory = root / "experience/EvoAgentBench/benchmark/data/splits"
    for domain, info in read(directory / "manifest.json")["splits"].items():
        path = directory / info["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"Split checksum failed for {domain}")
        split = read(path)
        if set(split["train"]) & set(split["test"]):
            raise ValueError("Overlapping EvoAgentBench splits")
        for part in ("train", "test"):
            if len(split[part]) != info[part]:
                raise ValueError(f"Unexpected {part} count")
        lookup = {}
        if domain in ("software_engineering", "knowledge_work"):
            name, col, prompt = (
                ("gdpval", "task_id", "prompt")
                if domain == "knowledge_work"
                else ("SWE-bench_Verified", "instance_id", "problem_statement")
            )
            lookup = {
                r[col]: r[prompt]
                for r in parquet(
                    root / f"data/{name}/data/*.parquet", f"{col},{prompt}"
                )
            }
        for key in islice(split["test"], limit):
            yield task(
                domain + "-" + str(key),
                lookup[key] if lookup else None,
                domain=domain,
                train_ids=split["train"],
                test_id=key,
                source=info["source_benchmark"],
                split_only=not lookup,
            )


def evomem(root, limit):
    path = (
        root
        / "experience/EvoMemBench/Cross-Episode-Knowledge/CROSSEP-KNOW/CL-bench_context_ge5.jsonl"
    )
    for row in islice(lines(path), limit):
        m = row["metadata"]
        yield task(
            m["task_id"],
            row["messages"][-1]["content"],
            context_id=m["context_id"],
            instructions=row["messages"][:-1],
            rubric_count=len(row["rubrics"]),
        )


def arena(root, limit):
    for p in sorted((root / "data/memoryarena").glob("*/data.jsonl")):
        for row in islice(lines(p), limit):
            if not row["questions"]:
                raise ValueError("Empty MemoryArena task group")
            yield task(
                f"{p.parent.name}-{row['id']}",
                row["questions"],
                domain=p.parent.name,
                group=row["id"],
            )


def evo_memory(root, limit):
    for i, row in enumerate(
        read(root / "experience/Evo-Memory/data/aime_2024.json")[:limit]
    ):
        yield task(f"aime-{i}", row["problem"], position=i)


def tau(root, limit):
    rows = read(root / "experience/tau2-bench/data/tau2/domains/retail/tasks.json")
    for row in rows[:limit]:
        yield task(
            row["id"],
            row["user_scenario"]["instructions"]["reason_for_call"],
            domain="retail",
        )


def claw(root, limit):
    for row in parquet(
        root / "data/gdpval/data/*.parquet",
        "task_id,prompt,occupation,reference_files",
        limit,
    ):
        for name in row["reference_files"] or []:
            if not (root / "data/gdpval" / name).is_file():
                raise ValueError(f"Missing GDPval attachment {name}")
        yield task(
            row["task_id"],
            row["prompt"],
            occupation=row["occupation"],
            files=row["reference_files"],
        )
