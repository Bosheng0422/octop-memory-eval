"""Persist real write traces and retrieval results at each history cutoff."""

import json
from collections import Counter
from contextlib import nullcontext

from memory_evals.core import progress
from memory_evals.core.files import digest, dump
from memory_evals.core.system import ExtractionUnavailable, MemorySystem
from memory_evals.datasets.catalog import PROFILES
from memory_evals.datasets.prepare import prepared
from memory_evals.metrics.extraction import outcome, summarize
from memory_evals.runner.resume import (
    Resume,
    boundary,
    header_for,
    save_boundary,
    signature,
)


def replay(
    dataset,
    path,
    out,
    system: MemorySystem,
    *,
    limit_users,
    limit_sessions,
    k=None,
    checkpoints=False,
    models=None,
    resume_from=None,
    from_session=None,
    workers=1,
    system_factory=None,
):
    if type(workers) is not int or not 1 <= workers <= progress.MAX_WORKERS:
        raise ValueError(f"Expected 1–{progress.MAX_WORKERS} replay workers")
    if workers > 1 and resume_from is not None:
        raise ValueError("Resume requires --workers 1")
    if (resume_from is None) != (from_session is None) or (
        from_session is not None and (type(from_session) is not int or from_session < 1)
    ):
        raise ValueError("Use --resume-from and --from-session together (1-based)")
    resume = Resume(resume_from, from_session) if resume_from is not None else None
    if resume:
        checkpoints = True
        if limit_users is None:
            limit_users = resume.header["limit_users"]
        if limit_sessions is None:
            limit_sessions = resume.header["limit_sessions"]
        if k is None and resume.header["k_source"] == "explicit":
            k = resume.header["k"]
    profile = PROFILES[dataset]
    if profile.mode == "task":
        raise ValueError(profile.note)
    dataset_units = None
    if path.is_dir():
        if limit_sessions is not None:
            raise ValueError(
                "Cannot truncate a prepared history. Prepare the desired source window instead."
            )
        dataset_units = json.loads((path / "manifest.json").read_bytes())["units"]
        groups = prepared(path, dataset, limit_users)
        path = path / "cases.jsonl"
    else:
        if profile.raw_load is None:
            raise ValueError("Use prepare before running this dataset")
        groups = profile.raw_load(path, limit_users, limit_sessions)

    workers = min(workers, limit_users or workers, dataset_units or workers)
    if workers > 1 and system_factory is None:
        raise ValueError("Parallel replay requires a system factory")
    out.mkdir(parents=True, exist_ok=False)
    if progress.ENABLED:
        progress.emit("planning")
        if path.name == "cases.jsonl":
            progress.emit("plan", **progress.workload(path.parent, limit_users or 0))
        progress.emit("verify")
    source_digest = digest(path)
    count = turns = queries = 0
    with system:
        sys_info = system.manifest_info()
        native = sys_info.get("name") == "octop"
        extraction_counts = Counter()
        info = dict(
            dataset=dataset,
            sha256=source_digest,
            dataset_units=dataset_units,
            unit_selection="prefix" if dataset_units is not None else None,
            workers=workers,
            system=sys_info,
            octop_memory=sys_info.get("octop_memory"),
            extractor=sys_info.get("extractor"),
            decoder=sys_info.get("decoder"),
            limit_users=limit_users,
            limit_sessions=limit_sessions,
            k=k if k is not None else sys_info.get("default_k"),
            k_source="explicit"
            if k is not None
            else ("octop-memory" if native else "unused"),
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

        if native:
            from memory_evals.systems.octop.environment import environment

            info["environment"] = environment()
            overrides = {}
            reasoning = info.get("models", {}).get("extractor", {}).get("reasoning")
            if reasoning:
                overrides["reasoning"] = reasoning
            if k is not None:
                overrides["k"] = k
            if sys_info["recall_mode"] != "recall":
                overrides["recall_mode"] = sys_info["recall_mode"]
                overrides["search_corpus"] = sys_info["search_corpus"]
            if info.get("models", {}).get("extractor", {}).get("constrain_ids"):
                overrides["constrain_ids"] = True
            info["overrides"] = overrides

        recoverable = native and checkpoints
        header = header_for(info) if recoverable else None
        if dataset == "longmemeval-v2":
            # Compact cases reference a separately validated trajectory store.
            info["history_sha256"] = json.loads(
                (path.parent / "manifest.json").read_bytes()
            )["history_sha256"]
            if recoverable:
                header["history_sha256"] = info["history_sha256"]
        if resume and header != resume.header:
            raise ValueError(
                "Resume configuration mismatch: check dataset, model and Octop settings"
            )
        if recoverable:
            dump(out / "resume.json", header)
        with (
            (out / "replay.jsonl").open("w", encoding="utf-8") as stream,
            (resume.source / "replay.jsonl").open("rb")
            if resume
            else nullcontext() as previous,
        ):
            if workers > 1:
                from memory_evals.runner.parallel import run_parallel

                count, turns, queries, unit_ids = run_parallel(
                    groups,
                    workers,
                    system_factory,
                    system,
                    out,
                    stream,
                    info,
                    k,
                    extraction_counts,
                )
            else:
                unit_ids = []
                for uid, sessions in groups:
                    unit_ids.append(uid)
                    count, turns, queries = _write_unit(
                        uid,
                        list(sessions),
                        len(unit_ids),
                        system,
                        out,
                        stream,
                        info,
                        extraction_counts,
                        count=count,
                        turns=turns,
                        queries=queries,
                        k=k,
                        failure_path=out / "extraction.json",
                        resume=resume,
                        previous=previous,
                    )
        if resume:
            if resume.target_unit is None:
                raise ValueError("Resume session out of range")
            info["resumed_from"] = dict(
                run=resume.source.name,
                from_session=from_session,
                unit=resume.target_unit,
                reused_sessions=resume.reused,
                replayed_sessions=count - resume.reused,
            )
        if native:
            info["extraction"] = summarize(extraction_counts)
        usage = system.usage_summary()
        if usage is not None:
            info["extractor_usage"] = usage

    if not count:
        raise ValueError("No sessions to evaluate")
    # Only complete replays can be scored.
    info["unit_ids"] = unit_ids
    info["workload"] = dict(
        units=len(unit_ids), sessions=count, turns=turns, queries=queries
    )
    dump(out / "manifest.json", dict(**info, sessions=count))
    progress.emit("replayed")


def _write_unit(
    uid,
    sessions,
    units,
    system,
    out,
    stream,
    info,
    extraction_counts,
    *,
    count,
    turns,
    queries,
    k,
    failure_path,
    first_failed=None,
    resume=None,
    previous=None,
):
    """Write one chronological history. All file indices refer to source order."""
    dataset = info["dataset"]
    checkpoints = info["checkpoints"]
    native = info["system"]["name"] == "octop"
    recoverable = native and checkpoints
    progress.emit("unit", unit=units)
    active = False
    prior = None
    for offset, s in enumerate(sessions):
        if first_failed is not None and units > first_failed.value:
            # Only earlier units can still contribute to a resumable prefix.
            return count, turns, queries
        last = offset + 1 == len(sessions)
        old = resume.take(previous, out, count, units, uid, s, last) if resume else None
        if old is not None:
            prior = old["trace"]
            quality = outcome(prior["extraction"])
            extraction_counts.update(quality)
            stream.write(json.dumps(old, ensure_ascii=False) + "\n")
            stream.flush()
            count += 1
            turns += len(s["dialogue"])
            queries += len(old["questions"])
            progress.emit(
                "reused",
                sessions=count,
                turns=turns,
                recalled=queries,
                **quality,
            )
            continue
        if not active:
            if prior is not None:
                system.restore(str(uid), boundary(out, count - 1), prior)
                progress.emit("restored", session=count)
            else:
                system.reset(str(uid))
            active = True
        progress.emit("ingest", session=count + 1, messages=len(s["dialogue"]))
        if not progress.ENABLED:
            print(
                dataset,
                uid,
                s["id"],
                "ingest",
                len(s["dialogue"]),
                flush=True,
            )
        try:
            trace = system.add_session(s["id"], s["dialogue"]).trace
        except ExtractionUnavailable as exc:
            extraction_counts.update(outcome(exc.extraction))
            # No final manifest: an incomplete run must not be scored.
            dump(
                failure_path,
                dict(
                    status="interrupted",
                    dataset=dataset,
                    octop_memory=info["octop_memory"],
                    extractor=info["extractor"],
                    k=info["k"],
                    session=count + 1,
                    unit=units,
                    reason=exc.extraction["failure_reason"],
                    requests=exc.extraction["requests"],
                    extraction=summarize(extraction_counts),
                    extractor_usage=system.usage_summary(),
                ),
            )
            raise
        quality = outcome(trace["extraction"]) if native else {}
        extraction_counts.update(quality)
        progress.emit(
            "extracted",
            candidates=len(trace["candidates"]),
            atoms=len(trace["atoms"]),
            episodes=len(trace.get("episodes", [])),
            failed=quality.get("failed", 0),
            truncated=quality.get("truncated", 0),
            reasoning_exhausted=quality.get("reasoning_exhausted", 0),
            budget_recovered=quality.get("budget_recovered", 0),
            split_recovered=quality.get("split_recovered", 0),
            parse_errors=quality.get("parse_errors", 0),
            episode_failures=quality.get("episode_failures", 0),
            page_failures=quality.get("page_failures", 0),
        )
        if checkpoints and s["questions"]:
            progress.emit("checkpoint")
        stamp = (
            system.checkpoint(out / "checkpoints" / f"{count}.sqlite")
            if checkpoints and s["questions"]
            else None
        )
        questions = []
        for q in s["questions"]:
            progress.emit("recall", question=queries + 1)
            res = system.search(
                q["question"],
                k=k,
                thread_id="probe-" + q["id"],
                as_of=q.get("as_of"),
            )
            queries += 1
            progress.emit("recalled", recalled=queries, hits=len(res.snippets))
            questions.append(
                dict(
                    **q,
                    latency_ms=res.latency_ms,
                    snippets=[h.to_snippet_dict() for h in res.snippets],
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
        if recoverable:
            if not last:
                row["after_sha256"] = save_boundary(system, out, count)
            row["resume_sha256"] = signature(units, uid, s, row)
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        count += 1
        turns += len(s["dialogue"])
        progress.emit(
            "flushed", sessions=count, turns=turns, messages=len(s["dialogue"])
        )
        if not progress.ENABLED:
            print(
                "candidates",
                len(trace["candidates"]),
                "active atoms",
                trace["active_atom_count"],
                "queries",
                len(questions),
                flush=True,
            )
    progress.emit("unit_done", unit=units)
    return count, turns, queries
