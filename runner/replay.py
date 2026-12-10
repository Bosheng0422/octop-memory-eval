"""Persist real write traces and retrieval results at each history cutoff."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from datasets.catalog import PROFILES
from datasets.dialogue import users
from datasets.prepare import prepared
from systems.base import MemorySystem
from systems.octop import OctopMemorySystem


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
    dataset,
    path,
    out,
    client_or_system,
    *,
    limit_users,
    limit_sessions,
    k,
    checkpoints=False,
    models=None,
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

    count = 0
    with TemporaryDirectory() as tmp:
        system = (
            client_or_system
            if isinstance(client_or_system, MemorySystem)
            else OctopMemorySystem(client_or_system, work_dir=Path(tmp))
        )
        with system:
            sys_info = system.manifest_info()
            info = dict(
                dataset=dataset,
                sha256=digest,
                system=sys_info,
                octop_memory=sys_info.get("octop_memory"),
                extractor=sys_info.get("extractor"),
                decoder=sys_info.get("decoder"),
                limit_users=limit_users,
                limit_sessions=limit_sessions,
                k=k,
                extraction_budget=sys_info.get("extraction_budget"),
                backend=sys_info.get("backend"),
                checkpoints=checkpoints,
                mode=profile.mode,
                endpoint_id=sys_info.get("endpoint_id"),
            )
            if models:
                info["models"] = {
                    role: spec.to_manifest()
                    for role, spec in models.items()
                    if spec is not None
                }

            with (out / "replay.jsonl").open("w", encoding="utf-8") as stream:
                for uid, sessions in groups:
                    system.reset(str(uid))
                    for s in sessions:
                        print(
                            dataset,
                            uid,
                            s["id"],
                            "ingest",
                            len(s["dialogue"]),
                            flush=True,
                        )
                        trace = system.add_session(s["id"], s["dialogue"]).trace
                        stamp = (
                            system.checkpoint(out / "checkpoints" / f"{count}.sqlite")
                            if checkpoints and s["questions"]
                            else None
                        )
                        questions = []
                        for q in s["questions"]:
                            res = system.search(
                                q["question"],
                                k=k,
                                thread_id="probe-" + q["id"],
                                as_of=q.get("as_of"),
                            )
                            questions.append(
                                dict(
                                    **q,
                                    latency_ms=res.latency_ms,
                                    snippets=[
                                        h.to_snippet_dict() for h in res.snippets
                                    ],
                                    rendered=res.rendered,
                                )
                            )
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
            usage = system.usage_summary()
            if usage is not None:
                info["extractor_usage"] = usage

    if not count:
        raise ValueError("No sessions to evaluate")
    # Only complete replays can be scored.
    write_json(out / "manifest.json", dict(**info, sessions=count))
