"""Score ranked turn or session IDs under shared history cutoffs."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Iterator
from typing import Any

from memory_evals.datasets.catalog import PROFILES
from memory_evals.datasets.prepare import prepared

EVIDENCE_MODES = frozenset({"turn", "session"})


def evidence_datasets() -> tuple[str, ...]:
    return tuple(
        name for name, profile in PROFILES.items() if profile.mode in EVIDENCE_MODES
    )


def question_key(user: str, question_id: str) -> str:
    return f"{user}/{question_id}"


def fingerprint(ranked: list[str]) -> str:
    payload = json.dumps(ranked, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def iter_cutoffs(dataset: str, data) -> Iterator[dict[str, Any]]:
    profile = PROFILES[dataset]
    if profile.mode not in EVIDENCE_MODES:
        raise ValueError(
            f"{dataset} does not expose turn or session evidence for ranked comparison"
        )
    for user, sessions in prepared(data, dataset):
        visible_turns: dict[str, str] = {}
        visible_sessions: set[str] = set()
        for session in sessions:
            for message in session["dialogue"]:
                turn = message["id"]
                if turn in visible_turns:
                    raise ValueError("duplicate turn id")
                visible_turns[turn] = session["id"]
            visible_sessions.add(session["id"])
            universe = (
                set(visible_sessions)
                if profile.mode == "session"
                else set(visible_turns)
            )
            for question in session["questions"]:
                evidence = set(question["evidence"])
                if evidence and question.get("abstain"):
                    raise ValueError("abstentions must have no evidence")
                if evidence - universe:
                    raise ValueError("evidence outside visible history")
                yield {
                    "key": question_key(user, question["id"]),
                    "evidence": evidence,
                    "abstain": bool(question.get("abstain")),
                    "kind": str(question.get("kind", "unknown")),
                    "universe": universe,
                    "sources": dict(visible_turns),
                    "mode": profile.mode,
                }


def map_ranked(
    ranked: Any, cutoff: dict[str, Any], k: int, *, enforce_budget: bool = True
) -> list[str]:
    if not isinstance(ranked, list) or any(
        not isinstance(item, str) or not item for item in ranked
    ):
        raise ValueError(f"expected at most {k} visible IDs per question")
    if enforce_budget and len(ranked) > k:
        raise ValueError(f"expected at most {k} visible IDs per question")
    if len(set(ranked)) != len(ranked):
        raise ValueError("duplicate retrieved turn")
    mapped = []
    for item in ranked:
        if cutoff["mode"] == "session":
            if item in cutoff["sources"]:
                mapped.append(cutoff["sources"][item])
            elif item in cutoff["universe"]:
                mapped.append(item)
            else:
                raise ValueError("future or unknown turn")
        elif item not in cutoff["universe"]:
            raise ValueError("future or unknown turn")
        else:
            mapped.append(item)
    return mapped


def score_hits(ranked: list[str], evidence: set[str]) -> dict[str, Any]:
    unique = list(dict.fromkeys(ranked))
    rank = next((i for i, hit in enumerate(ranked, 1) if hit in evidence), None)
    return {
        "rank": rank,
        "coverage": len(evidence.intersection(unique)) / len(evidence)
        if evidence
        else None,
        "returned": len(ranked),
        "extra": sum(hit not in evidence for hit in unique),
        "ranked": ranked,
        "response_sha256": fingerprint(ranked),
    }


def summarize(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("no evaluation questions")
    positive = [row for row in rows.values() if row["coverage"] is not None]
    negative = [
        row
        for row in rows.values()
        if row["coverage"] is None and not row.get("unlabeled")
    ]
    times = sorted(row["ms"] for row in rows.values() if "ms" in row)
    return {
        "positive": len(positive),
        "hit_rate@k": sum(row["rank"] is not None for row in positive) / len(positive)
        if positive
        else None,
        "hit@1": sum(row["rank"] == 1 for row in positive),
        "hit@k": sum(row["rank"] is not None for row in positive),
        "all@k": sum(row["coverage"] == 1 for row in positive),
        "coverage": statistics.mean(row["coverage"] for row in positive)
        if positive
        else None,
        "mrr@k": statistics.mean(
            1 / row["rank"] if row["rank"] else 0 for row in positive
        )
        if positive
        else None,
        "negative": len(negative),
        "unlabeled": len(rows) - len(positive) - len(negative),
        "nonempty_negative": sum(bool(row["returned"]) for row in negative),
        "p50_ms": statistics.median(times) if times else None,
        "p95_ms": times[math.ceil(len(times) * 0.95) - 1] if times else None,
    }


def compare(report: dict[str, Any], previous: dict[str, Any]) -> dict[str, list[str]]:
    if (
        report["spec"] != previous["spec"]
        or report["rows"].keys() != previous["rows"].keys()
    ):
        raise ValueError("incompatible run spec or questions")
    flips: dict[str, list[str]] = {"gained": [], "lost": []}
    for key, row in report["rows"].items():
        old = previous["rows"][key]
        if row["coverage"] is None:
            continue
        if bool(row["rank"]) != bool(old["rank"]):
            flips["gained" if row["rank"] else "lost"].append(key)
    return flips
