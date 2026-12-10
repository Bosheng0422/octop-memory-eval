"""Persist real write traces and the public recall result at each history cutoff."""

import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from datasets.catalog import PROFILES
from datasets.dialogue import users
from datasets.prepare import prepared
from session_memory import EXTRACTION_BUDGET

from .ingest import ReplayMemory
from .snapshot import checkpoint


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def recall(user, q, k):
    thread = "probe-" + q["id"]
    start = perf_counter()
    result = user.service.recall(
        q["question"], thread_id=thread, session_id=thread, limit=k
    )
    return dict(
        **q,
        latency_ms=round((perf_counter() - start) * 1000, 3),
        snippets=[asdict(s) for s in result.snippets],
        rendered=result.rendered,
    )


def replay(
    dataset, path, out, client, *, limit_users, limit_sessions, k, checkpoints=False
):
    profile = PROFILES[dataset]
    if profile.mode == "task":
        raise ValueError(profile.note)
    if path.is_dir():
        if limit_sessions is not None:
            raise ValueError(
                "Cannot truncate a prepared history. Prepare the desired source window instead."
            )
        groups = prepared(path, dataset, limit_users)
        path = path / "cases.jsonl"
    else:
        if dataset not in {"halumem", "locomo"}:
            raise ValueError("Use prepare before running this dataset")
        groups = users(dataset, path, limit_users, limit_sessions)
    out.mkdir(parents=True, exist_ok=False)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    info = dict(
        dataset=dataset,
        sha256=digest,
        octop_memory=version("octop-memory"),
        extractor=client.model,
        decoder=type(client).__name__,
        limit_users=limit_users,
        limit_sessions=limit_sessions,
        k=k,
        extraction_budget=EXTRACTION_BUDGET,
        backend="sqlite",
        checkpoints=checkpoints,
        mode=profile.mode,
        endpoint_id=getattr(client, "endpoint_id", None)
        if hasattr(type(client), "call_llm")
        else None,
    )
    count = 0
    with (
        TemporaryDirectory() as tmp,
        (out / "replay.jsonl").open("w", encoding="utf-8") as stream,
    ):
        for i, (uid, sessions) in enumerate(groups):
            with ReplayMemory(Path(tmp) / f"{i}.sqlite", client) as user:
                for s in sessions:
                    print(
                        dataset, uid, s["id"], "ingest", len(s["dialogue"]), flush=True
                    )
                    trace = user.ingest(s["id"], s["dialogue"])
                    stamp = (
                        checkpoint(user, out, count)
                        if checkpoints and s["questions"]
                        else None
                    )
                    questions = [recall(user, q, k) for q in s["questions"]]
                    row = dict(
                        user=uid,
                        checkpoint_sha256=stamp,
                        trace=trace,
                        questions=questions,
                        points=s["points"],
                        excluded=s["excluded"],
                    )
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                    count += 1
                    print(
                        "candidates",
                        len(trace["candidates"]),
                        "active atoms",
                        trace["active_atom_count"],
                        "queries",
                        len(questions),
                        flush=True,
                    )
    if not count:
        raise ValueError("No sessions to evaluate")
    # Only complete replays can be scored.
    write_json(out / "manifest.json", dict(**info, sessions=count))
