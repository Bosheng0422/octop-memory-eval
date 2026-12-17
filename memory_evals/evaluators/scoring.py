"""Score immutable traces. IDs measure provenance; only HaluMem has fact labels."""

import json
import shutil
from collections import Counter

from memory_evals.core import progress
from memory_evals.core.files import digest
from memory_evals.core.files import dump as write_json
from memory_evals.datasets.catalog import PROFILES
from memory_evals.metrics.coverage import aggregate, binary

from .judge import SUPPORT_SCHEMA, Judge, resolve_judge_client, support
from .personamem import PROTOCOL, PersonaMemReader


def visible(rendered):
    # The renderer echoes the query in a footer. It is never memory evidence.
    return rendered.partition("\n[/memory] (recalled by FTS query: ")[0]


def refs(rows):
    return {x for r in rows for x in r["raw_event_ids"]}


def assess_questions(
    row, active, raw, judge, support_client, mode, reader=None, saved=None
):
    for q in row["questions"]:
        progress.emit("question")
        body = visible(q["rendered"])
        choice = None
        if reader is not None:
            progress.emit("reading")
            choice = reader(q, body)
            progress.emit("answered")
        snippets = []
        for rank, s in enumerate(q["snippets"], start=1):
            key = s["source_id"]
            if s["layer"] == "atom" and key in active:
                sources = active[key]["raw_event_ids"]
            elif s["layer"] == "raw" and key in raw:
                sources = [key]
            else:
                sources = None
            if sources and mode == "session":
                sources = sorted({raw[event] for event in sources if event in raw})
            # Require the complete snippet in actual output, not just a matching ID.
            shown = bool(s["text"].strip()) and s["text"] in body
            snippets.append(
                dict(
                    rank=rank, id=key, layer=s["layer"], sources=sources, visible=shown
                )
            )
        evidence = []
        for fact in q["evidence"]:
            if judge:
                retrieved = judge.rate([s["text"] for s in q["snippets"]], fact)
                context = judge.rate([body], fact)
            else:
                matches = [s for s in snippets if fact in (s["sources"] or [])]
                retrieved = binary(bool(matches))
                context = binary(any(s["visible"] for s in matches))
            evidence.append(dict(gold=fact, recall=retrieved, context=context))
        sufficiency = None
        if saved is not None:
            sufficiency = saved.pop((row["user"], row["trace"]["session_id"], q["id"]))
        elif (
            (evidence or mode in {"context", "mcq"})
            and support_client
            and q.get("answer") is not None
            and not q.get("abstain")
            and not q.get("unscorable")
        ):
            from octop_memory.ports.llm import LLMClientError

            try:
                sufficiency = support(support_client, body, q["question"], q["answer"])
            except (LLMClientError, OSError):
                if choice is None:
                    raise
                sufficiency = {"supported": None, "error": "Judge request failed"}
        valid = choice is not None or (
            sufficiency.get("supported") is not None
            if sufficiency is not None
            else bool(evidence)
            and all(e["recall"]["score"] is not None for e in evidence)
        )
        progress.emit(
            "evaluated",
            valid=int(valid),
            invalid=int(not valid and bool(evidence or sufficiency)),
        )
        yield dict(
            id=q["id"],
            kind=q["kind"],
            ranked=snippets,
            evidence=evidence,
            sufficiency=sufficiency,
            **({"mcq": choice} if choice is not None else {}),
            context_chars=len(q["rendered"]),
            latency_ms=q["latency_ms"],
        )


def assess(
    rows, judge, support_client=None, mode="turn", *, reader=None, saved=None, start=1
):
    previous = None
    active = {}
    raw = {}
    candidate_sources = set()
    for index, row in enumerate(rows, start):
        progress.emit("storage", index=index, points=len(row["points"]))
        if row["user"] != previous:
            active.clear()
            raw.clear()
            candidate_sources.clear()
            previous = row["user"]
        trace = row["trace"]
        raw.update(dict.fromkeys(trace["raw"]["ids"], trace["session_id"]))
        pending = trace.get("candidates_pending", trace["candidates"])
        candidate_sources.update(refs(pending))
        for atom in trace["atoms"]:
            if atom["deprecated"]:
                active.pop(atom["id"], None)
            else:
                active[atom["id"]] = atom
        if len(active) != trace["active_atom_count"]:
            raise ValueError("Atom trace does not match checkpoint")
        stored = []
        excluded = Counter(row["excluded"])
        if judge:
            candidates = [c["assertion"] for c in pending]
            atoms = [a["assertion"] for a in active.values()]
            for point in row["points"]:
                if point["memory_source"] == "interference":
                    excluded["interference_points"] += 1
                    continue
                fact = point["memory_content"]
                stored.append(
                    dict(
                        gold=fact,
                        candidate=judge.rate(candidates, fact),
                        atom=judge.rate(atoms, fact),
                    )
                )
        else:
            atom_sources = refs(active.values())
            if mode == "session":
                seen_sources = {raw[e] for e in candidate_sources if e in raw}
                atom_sources = {raw[e] for e in atom_sources if e in raw}
            else:
                seen_sources = candidate_sources
            gold = sorted({x for q in row["questions"] for x in q["evidence"]})
            for event in gold:
                stored.append(
                    dict(
                        gold=event,
                        candidate=binary(event in seen_sources),
                        atom=binary(event in atom_sources),
                    )
                )
        yield dict(
            user=row["user"],
            session=trace["session_id"],
            submitted=trace["raw"]["submitted"],
            captured=trace["raw"]["count"],
            candidates=len(trace["candidates"]),
            active_atoms=len(active),
            decisions=dict(Counter(d["action"] for d in trace["decisions"])),
            warnings=trace["extraction"]["warnings"],
            excluded=dict(excluded),
            storage=stored,
            questions=list(
                assess_questions(
                    row, active, raw, judge, support_client, mode, reader, saved
                )
            ),
        )


def _copy_replay(source, out):
    """Branch an existing PersonaMem replay. Leave the original scores intact."""
    for name in ("manifest.json", "replay.jsonl", "scores.jsonl", "summary.json"):
        if (source / name).is_symlink():
            raise ValueError("Cannot rescore symlinks")
    info = json.loads((source / "manifest.json").read_bytes())
    if info["dataset"] != "personamem":
        raise ValueError("--source is only available for PersonaMem V1")
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "replay.jsonl", out / "replay.jsonl")
    info.update(checkpoints=False, rescored_from=digest(source / "manifest.json"))
    write_json(out / "manifest.json", info)


def _previous_support(source):
    summary = json.loads((source / "summary.json").read_bytes())
    saved = {}
    with (source / "scores.jsonl").open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            for q in row["questions"]:
                key = (row["user"], row["session"], q["id"])
                if key in saved:
                    raise ValueError("Duplicate PersonaMem score")
                saved[key] = q["sufficiency"]
    return saved, summary


def score(
    out,
    judge_model,
    provider="ollama",
    *,
    offline=False,
    judge_spec=None,
    judge_client=None,
    reader_spec=None,
    reader_client=None,
    personamem_raw=None,
    mcq_only=False,
    source=None,
    workers=1,
):
    if type(workers) is not int or not 1 <= workers <= progress.MAX_WORKERS:
        raise ValueError(f"Expected 1–{progress.MAX_WORKERS} scoring workers")
    if source is not None:
        if offline:
            raise ValueError("PersonaMem V1 requires an answering model")
        _copy_replay(source, out)
    info = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    profile = PROFILES[info["dataset"]]
    mode = profile.mode
    semantic = mode == "fact"
    # HaluMem's fact judge owns a single append-only evidence cache.
    if semantic:
        workers = 1
    if progress.ENABLED or workers > 1:
        plan = progress.replay_workload(out, info)
        workers = min(workers, plan["units"])
        progress.emit("scoring", workers=workers, **plan)
    mcq = mode == "mcq"
    if mcq_only and not mcq:
        raise ValueError("--mcq-only is only available for PersonaMem V1")
    if offline and mode in {"fact", "context", "mcq"}:
        raise ValueError(f"{mode} requires model-based scoring")
    if mode == "task":
        raise ValueError(profile.note)
    reader = saved = previous = None
    if mcq:
        if reader_client is None:
            from memory_evals.providers.config import resolve_model_spec
            from memory_evals.providers.factory import build_client

            reader_spec = reader_spec or resolve_model_spec("reader")
            if reader_spec.provider == "noop":
                raise ValueError("PersonaMem V1 requires an answering model")
            reader_client = build_client(reader_spec)
        reader = PersonaMemReader(reader_client, personamem_raw)
        if source and not mcq_only and (source / "summary.json").exists():
            saved, previous = _previous_support(source)
        reader.validate_replay(out / "replay.jsonl", info, saved)
    if judge_spec is not None:
        judge_model = judge_spec.model
        provider = judge_spec.provider
    judge = (
        Judge(
            judge_model,
            out / "judge.jsonl",
            provider,
            judge_spec=judge_spec,
        )
        if semantic
        else None
    )
    support_client = (
        None
        if offline or mode == "trace" or mcq_only or saved is not None
        else resolve_judge_client(
            judge_model,
            provider,
            schema=SUPPORT_SCHEMA,
            judge_spec=judge_spec,
            judge_client=judge_client,
        )
    )
    with (
        (out / "replay.jsonl").open("rb") as stream,
        (out / "scores.tmp").open("w", encoding="utf-8") as detail,
    ):
        if workers > 1:
            from .parallel import assess_parallel

            records = assess_parallel(
                stream, workers, mode, support_client, reader, saved
            )
        else:
            records = assess(
                map(json.loads, stream),
                judge,
                support_client,
                mode,
                reader=reader,
                saved=saved,
            )

        def scored():
            i = 0
            for i, record in enumerate(records, 1):
                print(
                    json.dumps(record, ensure_ascii=False),
                    file=detail,
                    flush=progress.ENABLED,
                )
                progress.emit("scored", scored=i)
                yield record
            if saved or i != info["sessions"]:
                raise ValueError("Incomplete replay")

        summary = aggregate(scored())
    progress.emit("summary")
    (out / "scores.tmp").replace(out / "scores.jsonl")
    judge_usage = (
        support_client.usage_summary()
        if support_client and hasattr(support_client, "usage_summary")
        else None
    )
    fact_judge_usage = (
        judge.client.usage_summary()
        if judge and hasattr(judge.client, "usage_summary")
        else None
    )
    summary.update(
        run=info,
        score_workers=workers,
        unit={
            "fact": "memory_point",
            "turn": "dialogue_id_proxy",
            "session": "session_id_proxy",
            "context": "reference_support",
            "mcq": "mcq_accuracy",
            "trace": "trace_only",
        }[mode],
        basis="octop-memory diagnostic",
        judge_provider=provider if support_client else None,
        endpoint_id=getattr(support_client, "endpoint_id", None),
        judge=judge_model if support_client else None,
        judge_spec=judge_spec.to_manifest() if judge_spec and support_client else None,
        judge_usage=judge_usage,
        fact_judge_usage=fact_judge_usage,
    )
    if mcq:
        summary.update(
            primary_metric="mcq_accuracy",
            basis="PersonaMem V1 discriminative QA",
            protocol=PROTOCOL,
            reader=reader_spec.model
            if reader_spec
            else getattr(reader_client, "model", None),
            reader_spec=reader_spec.to_manifest() if reader_spec else None,
            reader_usage=reader_client.usage_summary()
            if hasattr(reader_client, "usage_summary")
            else None,
        )
        if previous:
            for key in ("judge", "judge_spec", "judge_provider", "endpoint_id"):
                summary[key] = previous.get(key)
            summary["reused_sufficiency"] = True
    if "extraction" in info:
        summary["extraction"] = info["extraction"]
    write_json(out / "summary.json", summary)
    return summary
