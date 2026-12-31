"""Same-caliber ranked evidence runs for local systems and imported competitors."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from memory_evals.core.files import digest
from memory_evals.datasets.catalog import PROFILES
from memory_evals.evaluators.ranked import (
    compare,
    evidence_datasets,
    iter_cutoffs,
    map_ranked,
    question_key,
    score_hits,
    summarize,
)
from memory_evals.evaluators.scoring import score
from memory_evals.reporting.ranked import write_report
from memory_evals.runner.replay import replay


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate prediction key")
        result[key] = value
    return result


def dataset_spec(dataset: str, data: Path, k: int) -> dict[str, Any]:
    if dataset not in evidence_datasets():
        raise ValueError(f"unsupported evidence dataset: {dataset}")
    info = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    cases = data / "cases.jsonl"
    if (
        info.get("dataset") != dataset
        or not PROFILES[dataset].accepts_mode(info.get("mode"))
        or info.get("sha256") != digest(cases)
    ):
        raise ValueError("Mismatched or modified dataset preparation")
    return {
        "dataset": dataset,
        "sha256": info["sha256"],
        "k": k,
        "mode": PROFILES[dataset].mode,
    }


def load_predictions(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    payload = json.loads(raw, object_pairs_hook=_unique_keys)
    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("system"), str)
        or not payload["system"].strip()
        or not isinstance(payload.get("rows"), dict)
        or not isinstance(payload.get("spec"), dict)
    ):
        raise ValueError("expected system name, spec and prediction rows")
    return payload, hashlib.sha256(raw).hexdigest()


def _score_rows(dataset, data, ranked_rows, k, latencies=None, *, enforce_budget=True):
    rows = {}
    expected = []
    for cutoff in iter_cutoffs(dataset, data):
        expected.append(cutoff["key"])
        if cutoff["key"] not in ranked_rows:
            raise ValueError(f"missing predictions for {cutoff['key']}")
        mapped = map_ranked(
            ranked_rows[cutoff["key"]], cutoff, k, enforce_budget=enforce_budget
        )
        row = score_hits(mapped, cutoff["evidence"])
        row["kind"] = cutoff["kind"]
        if not cutoff["evidence"] and not cutoff["abstain"]:
            row["unlabeled"] = True
        if latencies and cutoff["key"] in latencies:
            row["ms"] = latencies[cutoff["key"]]
        if cutoff["key"] in rows:
            raise ValueError("duplicate question id")
        rows[cutoff["key"]] = row
    extra = set(ranked_rows) - set(expected)
    if extra:
        raise ValueError("incompatible predictions spec or questions")
    return rows


def _atoms_and_raw(records):
    previous = None
    active = {}
    raw = {}
    for record in records:
        if record["user"] != previous:
            active.clear()
            raw.clear()
            previous = record["user"]
        trace = record["trace"]
        raw.update(dict.fromkeys(trace["raw"]["ids"], trace["session_id"]))
        for atom in trace["atoms"]:
            if atom["deprecated"]:
                active.pop(atom["id"], None)
            else:
                active[atom["id"]] = atom
        yield record, active, raw


def ranked_from_run(run: Path) -> tuple[dict[str, list[str]], dict[str, float], dict]:
    info = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    ranked: dict[str, list[str]] = {}
    latencies: dict[str, float] = {}
    scores = run / "scores.jsonl"
    if scores.is_file():
        with scores.open(encoding="utf-8") as stream:
            for record in map(json.loads, stream):
                for question in record["questions"]:
                    key = question_key(record["user"], question["id"])
                    ids = []
                    for snippet in question["ranked"]:
                        for source in snippet.get("sources") or []:
                            if source not in ids:
                                ids.append(source)
                    ranked[key] = ids
                    if "latency_ms" in question:
                        latencies[key] = question["latency_ms"]
        return ranked, latencies, info

    replay_path = run / "replay.jsonl"
    if not replay_path.is_file():
        raise ValueError("from-run needs scores.jsonl or replay.jsonl")
    mode = PROFILES[info["dataset"]].mode
    with replay_path.open(encoding="utf-8") as stream:
        records = list(map(json.loads, stream))
    for record, active, raw in _atoms_and_raw(records):
        for question in record["questions"]:
            ids = []
            for snippet in question["snippets"]:
                key = snippet["source_id"]
                if snippet.get("layer") == "atom" and key in active:
                    sources = active[key]["raw_event_ids"]
                elif snippet.get("layer") == "raw" and key in raw:
                    sources = [key]
                elif snippet.get("raw_event_ids"):
                    sources = snippet["raw_event_ids"]
                else:
                    sources = []
                if sources and mode == "session":
                    sources = sorted({raw[event] for event in sources if event in raw})
                for source in sources:
                    if source not in ids:
                        ids.append(source)
            ranked[question_key(record["user"], question["id"])] = ids
            if "latency_ms" in question:
                latencies[question_key(record["user"], question["id"])] = question[
                    "latency_ms"
                ]
    return ranked, latencies, info


def _attach_baseline(report, baseline: Path | None, strict: bool):
    if baseline is None:
        if strict:
            raise ValueError("strict comparison needs --baseline")
        return report
    previous = json.loads((baseline / "report.json").read_text(encoding="utf-8"))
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
            for key, row in report["rows"].items()
            if row["response_sha256"] != previous["rows"][key]["response_sha256"]
        ]
    return report


def evaluate(
    dataset: str,
    data: Path,
    out: Path,
    *,
    k: int = 5,
    predictions: Path | None = None,
    from_run: Path | None = None,
    system=None,
    baseline: Path | None = None,
    strict: bool = False,
    models=None,
) -> dict[str, Any]:
    sources = sum(item is not None for item in (predictions, from_run, system))
    if sources != 1:
        raise ValueError("choose exactly one of --predictions, --from-run or --system")
    if out.exists():
        raise FileExistsError(out)
    spec = dataset_spec(dataset, data, k)
    latencies = None
    if predictions is not None:
        payload, prediction_digest = load_predictions(predictions)
        if payload["spec"] != spec:
            raise ValueError("incompatible predictions spec or questions")
        ranked_rows = payload["rows"]
        environment = {
            "system": payload["system"].strip(),
            "predictions_sha256": prediction_digest,
        }
    elif from_run is not None:
        ranked_rows, latencies, info = ranked_from_run(from_run)
        if info.get("dataset") != dataset:
            raise ValueError("from-run dataset does not match")
        run_k = info.get("k")
        if run_k is not None and run_k != k:
            raise ValueError("from-run k does not match --k")
        environment = {
            "system": (info.get("system") or {}).get("name", "unknown"),
            "run": from_run.name,
            "manifest_sha256": digest(from_run / "manifest.json"),
        }
    else:
        replay_dir = out / "run"
        replay(
            dataset,
            data,
            replay_dir,
            system,
            limit_users=None,
            limit_sessions=None,
            k=k,
            models=models,
        )
        score(replay_dir, "unused", offline=True)
        ranked_rows, latencies, info = ranked_from_run(replay_dir)
        environment = {
            "system": (info.get("system") or {}).get("name", system.name),
            "run": "run",
            "manifest_sha256": digest(replay_dir / "manifest.json"),
        }

    rows = _score_rows(
        dataset,
        data,
        ranked_rows,
        k,
        latencies,
        enforce_budget=predictions is not None,
    )
    groups = sorted({row["kind"] for row in rows.values()})
    report = {
        "spec": spec,
        "environment": environment,
        "summary": summarize(rows),
        "by_kind": {
            kind: summarize(
                {key: row for key, row in rows.items() if row["kind"] == kind}
            )
            for kind in groups
        },
        "rows": rows,
    }
    _attach_baseline(report, baseline, strict)
    write_report(report, out)
    return report


def compare_reports(paths: list[Path], out: Path) -> dict[str, Any]:
    if len(paths) < 2:
        raise ValueError("compare-evidence needs at least two ranked reports")
    if out.exists():
        raise FileExistsError(out)
    reports = []
    for path in paths:
        report_path = path / "report.json" if path.is_dir() else path
        reports.append(json.loads(report_path.read_text(encoding="utf-8")))
    spec = reports[0]["spec"]
    keys = reports[0]["rows"].keys()
    for report in reports[1:]:
        if report["spec"] != spec or report["rows"].keys() != keys:
            raise ValueError("incompatible run spec or questions")
    index = {
        "spec": spec,
        "systems": [
            {
                "system": report["environment"].get("system"),
                "summary": report["summary"],
                "environment": report["environment"],
            }
            for report in reports
        ],
    }
    write_report({"spec": spec, "systems": index["systems"], "rows": {}}, out, index)
    return index
