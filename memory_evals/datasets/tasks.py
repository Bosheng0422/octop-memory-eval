"""Task-only exports. These require external execution before evaluation."""

import hashlib
from itertools import islice

from .common import lines, parquet, read, task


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
