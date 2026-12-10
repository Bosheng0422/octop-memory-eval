"""Score immutable traces. IDs measure provenance; only HaluMem has fact labels."""

import json
from collections import Counter

from datasets.catalog import PROFILES
from datasets.prepare import dump as write_json
from metrics.coverage import aggregate, binary
from providers.clients import build_client, client

from .judge import SUPPORT_SCHEMA, Judge, support


def visible(rendered):
    # The renderer echoes the query in a footer. It is never memory evidence.
    return rendered.partition("\n[/memory] (recalled by FTS query: ")[0]


def refs(rows):
    return {x for r in rows for x in r["raw_event_ids"]}


def assess_questions(row, active, raw, judge, support_client, mode):
    for q in row["questions"]:
        body = visible(q["rendered"])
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
        sufficiency = (
            support(support_client, body, q["question"], q["answer"])
            if (evidence or mode == "context")
            and support_client
            and q.get("answer") is not None
            and not q.get("abstain")
            and not q.get("unscorable")
            else None
        )
        yield dict(
            id=q["id"],
            kind=q["kind"],
            ranked=snippets,
            evidence=evidence,
            sufficiency=sufficiency,
            context_chars=len(q["rendered"]),
            latency_ms=q["latency_ms"],
        )


def assess(rows, judge, support_client=None, mode="turn"):
    previous = None
    active = {}
    raw = {}
    candidate_sources = set()
    for row in rows:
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
                assess_questions(row, active, raw, judge, support_client, mode)
            ),
        )


def score(
    out,
    judge_model,
    provider="ollama",
    *,
    offline=False,
    judge_spec=None,
    judge_client=None,
):
    info = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    profile = PROFILES[info["dataset"]]
    mode = profile.mode
    semantic = mode == "fact"
    if offline and mode in {"fact", "context"}:
        raise ValueError(f"{mode} requires semantic judging")
    if mode == "task":
        raise ValueError(profile.note)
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
    if offline or mode == "trace":
        support_client = None
    elif judge_client is not None:
        support_client = judge_client
    elif judge_spec is not None:
        support_client = build_client(judge_spec, schema=SUPPORT_SCHEMA)
    else:
        support_client = client("judge", provider, judge_model, schema=SUPPORT_SCHEMA)
    with (
        (out / "replay.jsonl").open(encoding="utf-8") as stream,
        (out / "scores.tmp").open("w", encoding="utf-8") as detail,
    ):

        def scored():
            i = 0
            for i, record in enumerate(
                assess(map(json.loads, stream), judge, support_client, mode), 1
            ):
                print(json.dumps(record, ensure_ascii=False), file=detail)
                yield record
            if i != info["sessions"]:
                raise ValueError("Incomplete replay")

        summary = aggregate(scored())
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
        unit={
            "fact": "memory_point",
            "turn": "dialogue_id_proxy",
            "session": "session_id_proxy",
            "context": "reference_support",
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
    write_json(out / "summary.json", summary)
    return summary
