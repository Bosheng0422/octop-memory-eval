"""Offline evidence diagnostics over prepared cases, without an extractor or QA judge."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sqlite3
import statistics
import tempfile
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import octop_memory
from octop_memory import Memory, MemoryService
from octop_memory.types import RawEvent

from .compat import close_memory

DATASETS = ("locomo", "longmemeval-s", "beam", "timlmembench")


def probe(
    service: MemoryService, query: str, expected: set[str], sources: dict[str, str]
) -> dict[str, Any]:
    start = time.perf_counter()
    result = service.search(query, max_results=5, corpus="memory")
    elapsed = time.perf_counter() - start
    row = score_hits([s["source_id"] for s in result["hits"]], expected, sources)
    # Outside the timed region. Keep order and every public field without exporting conversations.
    row["response_sha256"] = hashlib.sha256(
        json.dumps(result, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    row["ms"] = round(elapsed * 1000, 3)
    return row


def score_hits(
    turns: list[str], expected: set[str], sources: dict[str, str]
) -> dict[str, Any]:
    if (
        not isinstance(turns, list)
        or len(turns) > 5
        or any(not isinstance(t, str) or t not in sources for t in turns)
    ):
        raise ValueError("expected at most five visible turn IDs per question")
    if len(set(turns)) != len(turns):
        raise ValueError("duplicate retrieved turn")
    # A session may occupy several snippet slots. Never count it twice toward coverage.
    hits = [sources[t] for t in turns]
    rank = next((i for i, hit in enumerate(hits, 1) if hit in expected), None)
    return {
        "rank": rank,
        "coverage": len(expected.intersection(hits)) / len(expected)
        if expected
        else None,
        "returned": len(hits),
        "extra": sum(h not in expected for h in hits),
    }


def replay(
    unit: dict[str, Any], *, by_session: bool
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Use one fresh SQLite namespace per history. Add only turns visible before the question."""
    with tempfile.TemporaryDirectory() as directory:
        memory = Memory(
            namespace="evidence",
            backend_config={"db_path": str(Path(directory) / "unit.sqlite")},
        )
        try:
            yield from replay_sessions(memory, unit, by_session=by_session)
        finally:
            close_memory(memory)


def replay_sessions(
    memory: Memory | None,
    unit: dict[str, Any],
    *,
    by_session: bool,
    predictions: dict | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    service = MemoryService(memory) if memory is not None else None
    sources: dict[str, str] = {}
    for session in unit["sessions"]:
        batch = []
        for msg in session["dialogue"]:
            turn = msg["id"]
            if turn in sources:
                raise ValueError("duplicate turn id")
            sources[turn] = session["id"] if by_session else turn
            if memory is None:
                continue
            stamp = datetime.fromisoformat(msg["timestamp"])
            batch.append(
                RawEvent(
                    id=turn,
                    host="eval",
                    session_id=session["id"],
                    thread_id=None,
                    user=None,
                    timestamp=stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC),
                    event_type="user_message"
                    if msg["role"] == "user"
                    else "assistant_message",
                    content=msg["content"],
                )
            )
        if memory is not None:
            memory.add_raw_batch(batch)
        for q in session["questions"]:
            refs = set(q["evidence"])
            if refs and q.get("abstain"):
                raise ValueError("abstentions must have no evidence")
            if refs.difference(sources.values()):
                raise ValueError("evidence outside visible history")
            key = f"{unit['user']}/{q['id']}"
            if service is not None:
                row = probe(service, q["question"], refs, sources)
            elif predictions is not None and key in predictions:
                row = score_hits(predictions[key], refs, sources)
            else:
                raise ValueError(f"missing predictions for {key}")
            if not refs and not q.get("abstain"):
                row["unlabeled"] = True
            row["kind"] = str(q.get("kind", "unknown"))
            yield key, row


def summarize(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("no evaluation questions")
    positive = [r for r in rows.values() if r["coverage"] is not None]
    negative = [
        r for r in rows.values() if r["coverage"] is None and not r.get("unlabeled")
    ]
    times = sorted(r["ms"] for r in rows.values() if "ms" in r)
    return {
        "positive": len(positive),
        "hit_rate@5": sum(r["rank"] is not None for r in positive) / len(positive)
        if positive
        else None,
        "hit@1": sum(r["rank"] == 1 for r in positive),
        "hit@5": sum(r["rank"] is not None for r in positive),
        "all@5": sum(r["coverage"] == 1 for r in positive),
        "coverage": statistics.mean(r["coverage"] for r in positive)
        if positive
        else None,
        "mrr@5": statistics.mean(1 / r["rank"] if r["rank"] else 0 for r in positive)
        if positive
        else None,
        "negative": len(negative),
        "unlabeled": len(rows) - len(positive) - len(negative),
        "nonempty_negative": sum(bool(r["returned"]) for r in negative),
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


def environment() -> dict[str, str]:
    # Hash the imported implementation. Two source trees can report the same distribution version.
    root = Path(octop_memory.__file__).parent
    code = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        code.update(path.relative_to(root).as_posix().encode())
        code.update(hashlib.sha256(path.read_bytes()).digest())
    return {
        "code_sha256": code.hexdigest(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
    }


def evaluate(
    dataset: str,
    prepared: Path,
    *,
    baseline: Path | None = None,
    strict: bool = False,
    predictions: Path | None = None,
) -> dict:
    """Replay one dataset or rescore external ranked turn IDs at the same cutoffs."""
    if dataset not in DATASETS:
        raise ValueError(f"unsupported evidence dataset: {dataset}")
    if strict and (baseline is None or predictions is not None):
        raise ValueError("strict comparison needs two local search runs")
    external = None
    if predictions is not None:
        data = predictions.read_bytes()
        prediction_digest = hashlib.sha256(data).hexdigest()
        external = json.loads(data, object_pairs_hook=_unique_keys)
        if (
            not isinstance(external, dict)
            or not isinstance(external.get("system"), str)
            or not external["system"].strip()
            or not isinstance(external.get("rows"), dict)
        ):
            raise ValueError("expected system name and prediction rows")
    path = prepared / dataset / "cases.jsonl"
    digest = hashlib.sha256()
    rows = {}
    by_session = dataset == "longmemeval-s"
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            unit = json.loads(line)
            entries = (
                replay(unit, by_session=by_session)
                if external is None
                else replay_sessions(
                    None, unit, by_session=by_session, predictions=external["rows"]
                )
            )
            for key, row in entries:
                if key in rows:
                    raise ValueError("duplicate question id")
                rows[key] = row
    spec = {
        "dataset": dataset,
        "sha256": digest.hexdigest(),
        "k": 5,
        "mode": "raw-turns-v1",
    }
    if external is not None:
        if external.get("spec") != spec or external["rows"].keys() != rows.keys():
            raise ValueError("incompatible predictions spec or questions")
        source = {
            "system": external["system"],
            "predictions_sha256": prediction_digest,
        }
    else:
        source = environment()
    groups = sorted({row["kind"] for row in rows.values()})
    by_kind = {
        kind: summarize({k: v for k, v in rows.items() if v["kind"] == kind})
        for kind in groups
    }
    report = {
        "spec": spec,
        "environment": source,
        "summary": summarize(rows),
        "by_kind": by_kind,
        "rows": rows,
    }
    if baseline is not None:
        previous = json.loads(baseline.read_text(encoding="utf-8"))
        report["flips"] = compare(report, previous)
        report["baseline"] = {
            "summary": previous["summary"],
            "environment": previous["environment"],
        }
        if strict:
            if any("response_sha256" not in row for row in previous["rows"].values()):
                raise ValueError(
                    "baseline has no response fingerprints, replay it with the same runner"
                )
            report["changed_responses"] = [
                key
                for key, row in rows.items()
                if row["response_sha256"] != previous["rows"][key]["response_sha256"]
            ]
    return report


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate prediction key")
        result[key] = value
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--require-identical",
        action="store_true",
        help="fail if any ordered search response differs from --baseline",
    )
    args = parser.parse_args()
    if args.require_identical and not args.baseline:
        parser.error("--require-identical needs --baseline")
    if args.out.exists():
        parser.error("choose a new output path")
    report = evaluate(
        args.dataset,
        args.prepared,
        baseline=args.baseline,
        strict=args.require_identical,
    )
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
    if "flips" in report:
        print({k: len(v) for k, v in report["flips"].items()})
    print(report["spec"], report["summary"])
    if report.get("changed_responses"):
        raise SystemExit(
            f"{len(report['changed_responses'])} search responses changed, see {args.out}"
        )


if __name__ == "__main__":
    main()
