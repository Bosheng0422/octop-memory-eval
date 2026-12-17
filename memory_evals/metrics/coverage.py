from collections import Counter


def fraction(hits, total):
    return dict(hits=hits, total=total, rate=round(hits / total, 5) if total else None)


def summarize(ratings):
    scores = Counter(r["score"] for r in ratings)
    n = sum(scores.values()) - scores[None]
    return {**fraction(scores[2], n), "partial": scores[1], "invalid": scores[None]}


def binary(hit):
    return {"score": 2 if hit else 0}


def aggregate(records):
    counts = Counter()
    decisions = Counter()
    excluded = Counter()
    last = {}
    overall = Counter()
    choices = {}

    def add_choice(counter, choice):
        counter["total"] += 1
        counter["hits"] += choice["correct"]
        counter["unparsed"] += choice["predicted_answer"] is None
        counter["with_profile"] += bool(choice["basic_profile"])

    def accuracy(counter):
        return {
            **fraction(counter["hits"], counter["total"]),
            "unparsed": counter["unparsed"],
            "with_profile": counter["with_profile"],
        }

    grades = {k: [] for k in ("candidate", "atom", "recall", "context")}
    hit = {"recall": [], "context": []}
    for row in records:
        last[row["user"]] = row["active_atoms"]
        decisions.update(row["decisions"])
        excluded.update(row["excluded"])
        for name in ("submitted", "captured", "candidates"):
            counts[name] += row[name]
        counts["warnings"] += len(row["warnings"])
        for item in row["storage"]:
            for key in ("candidate", "atom"):
                grades[key].append(item[key])
        for q in row["questions"]:
            counts["queries"] += 1
            counts["empty_contexts"] += not q["context_chars"]
            counts["snippets"] += len(q["ranked"])
            counts["visible"] += sum(s["visible"] for s in q["ranked"])
            counts["unknown_sources"] += sum(s["sources"] is None for s in q["ranked"])
            if "mcq" in q:
                add_choice(overall, q["mcq"])
                add_choice(choices.setdefault(q["kind"], Counter()), q["mcq"])
            if q["sufficiency"] is not None:
                val = q["sufficiency"]["supported"]
                counts["invalid_support"] += val is None
                counts["valid_support"] += val is not None
                counts["supported"] += val is True
            if not q["evidence"]:
                excluded["queries_without_positive_evidence"] += 1
                continue
            for key in hit:
                scores = [e[key] for e in q["evidence"]]
                grades[key].extend(scores)
                if all(g["score"] is not None for g in scores):
                    hit[key].append(sum(g["score"] == 2 for g in scores) / len(scores))

    def quality(key):
        values = hit[key]
        return dict(
            coverage=summarize(grades[key]),
            hit_at_k=fraction(sum(v > 0 for v in values), len(values)),
            all_evidence=fraction(values.count(1), len(values)),
        )

    result = dict(
        users=len(last),
        queries=counts["queries"],
        excluded=dict(excluded),
        storage=dict(
            capture=fraction(counts["captured"], counts["submitted"]),
            candidates=counts["candidates"],
            active_atoms=sum(last.values()),
            decisions=dict(decisions),
            warnings=counts["warnings"],
            candidate_coverage=summarize(grades["candidate"]),
            atom_coverage=summarize(grades["atom"]),
        ),
        recall=dict(**quality("recall"), unknown_sources=counts["unknown_sources"]),
        context=dict(
            **quality("context"),
            sufficiency={
                **fraction(counts["supported"], counts["valid_support"]),
                "invalid": counts["invalid_support"],
            },
            empty=counts["empty_contexts"],
            snippet_retention=fraction(counts["visible"], counts["snippets"]),
        ),
    )
    if choices:
        result["mcq_accuracy"] = accuracy(overall)
        result["mcq_by_kind"] = {kind: accuracy(c) for kind, c in choices.items()}
    return result
