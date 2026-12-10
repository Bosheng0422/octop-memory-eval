"""Emit one auditable, validated JSONL stream per dataset. No model calls."""

import hashlib
import json
from collections import Counter

from session_memory import _events

from .catalog import PROFILES
from .common import case, lines, session
from .experience import trajectory_turns


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def validate(row, mode):
    if mode == "task":
        if not row["task_id"] or (
            not row["prompt"] and not row["metadata"].get("split_only")
        ):
            raise ValueError("Missing task ID or prompt")
        return Counter(tasks=1, split_only=int(bool(row["metadata"].get("split_only"))))
    counts = Counter()
    events = set()
    sessions = set()
    probes = set()
    for s in row["sessions"]:
        sid = s["id"]
        if sid in sessions or not s["dialogue"]:
            raise ValueError(f"Duplicate or empty session {sid}")
        sessions.add(sid)
        turns = _events(sid, s["dialogue"])
        ids = {t["id"] for t in turns}
        if events & ids:
            raise ValueError(f"Repeated event in {sid}")
        events.update(ids)
        counts["sessions"] += 1
        counts["turns"] += len(turns)
        counts["points"] += len(s["points"])
        for q in s["questions"]:
            if not q["question"] or q["id"] in probes:
                raise ValueError(f"Missing query or duplicate ID {q['id']}")
            probes.add(q["id"])
            if mode in ("turn", "session"):
                universe = events if mode == "turn" else sessions
                if not set(q["evidence"]) <= universe:
                    raise ValueError(f"Unresolved or future reference in {q['id']}")
            counts["queries"] += 1
            counts["no_positive_evidence"] += not q["evidence"]
    if not sessions:
        raise ValueError("Missing history")
    return counts


def prepare_trajectories(root, folder, rows):
    wanted = {key for row in rows for key in row["trajectory_ids"]}
    offsets = {}
    with (folder / "history.jsonl").open("xb") as stream:
        for t in lines(root / "data/longmemeval-v2/trajectories.jsonl"):
            key = t["id"]
            if key not in wanted:
                continue
            turns = trajectory_turns(t)
            _events(key, session(key, turns)["dialogue"])
            offsets[key] = (stream.tell(), len(turns))
            stream.write((json.dumps([key, turns], ensure_ascii=False) + "\n").encode())
            if len(offsets) == len(wanted):
                break
    if set(offsets) != wanted:
        raise ValueError("Unresolved trajectory IDs")
    return offsets


def expand(row, stream):
    history = []
    for i, (ref, offset) in enumerate(
        zip(row["trajectory_ids"], row["offsets"], strict=True)
    ):
        stream.seek(offset)
        key, turns = json.loads(stream.readline())
        if key != ref:
            raise ValueError("Trajectory index mismatch")
        history.append(session(key, turns, i))
    return case(row["user"], history, [row["probe"]])


def prepare_one(root, key, out, limit):
    profile = PROFILES[key]
    folder = out / key
    folder.mkdir()
    name = "tasks.jsonl" if profile.mode == "task" else "cases.jsonl"
    totals = Counter()
    identifiers = set()
    rows = profile.load(root, limit)
    if key == "longmemeval-v2":
        rows = list(rows)
        lookup = prepare_trajectories(root, folder, rows)
    with (folder / name).open("x", encoding="utf-8") as f:
        for row in rows:
            uid = row["task_id"] if profile.mode == "task" else row["user"]
            if uid in identifiers:
                raise ValueError(f"Duplicate unit {uid}")
            identifiers.add(uid)
            if key == "longmemeval-v2":
                ids = row["trajectory_ids"]
                if not ids or len(set(ids)) != len(ids) or not row["probe"]["question"]:
                    raise ValueError("Invalid V2 query or stack")
                row["offsets"] = [lookup[k][0] for k in ids]
                totals.update(
                    dict(
                        sessions=len(ids),
                        turns=sum(lookup[k][1] for k in ids),
                        queries=1,
                    )
                )
            else:
                totals.update(validate(row, profile.mode))
            print(json.dumps(row, ensure_ascii=False), file=f)
    if not identifiers:
        raise ValueError("Empty dataset")
    info = dict(
        dataset=key,
        source=profile.source,
        subset=profile.subset,
        mode=profile.mode,
        boundary=profile.boundary,
        note=profile.note,
        limit=limit,
        units=len(identifiers),
        counts=dict(totals),
        file=name,
        sha256=digest(folder / name),
    )
    if key == "longmemeval-v2":
        info["history_sha256"] = digest(folder / "history.jsonl")
    if (root / "manifest.json").is_file():
        repos = json.loads((root / "manifest.json").read_text())["repositories"]
        info["source_revision"] = repos.get(profile.source, {}).get("commit")
    dump(folder / "manifest.json", info)
    return info


def prepare(root, out, keys, limit):
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    for key in keys:
        try:
            info = prepare_one(root, key, out, limit)
            report[key] = info
            print(key, info["mode"], info["units"], info["counts"], flush=True)
        except Exception as exc:
            report[key] = {"error": f"{type(exc).__name__}: {exc}"}
            print(key, report[key]["error"], flush=True)
    dump(out / "index.json", report)
    if any("error" in entry for entry in report.values()):
        raise ValueError(f"Some profiles failed, see {out / 'index.json'}")
    return report


def prepared(folder, key, limit=None):
    info = json.loads((folder / "manifest.json").read_text())
    mode = PROFILES[key].mode
    if mode == "task":
        raise ValueError(
            f"{key} requires an execution environment: {PROFILES[key].note}"
        )
    path = folder / "cases.jsonl"
    if info["dataset"] != key or info["mode"] != mode or info["sha256"] != digest(path):
        raise ValueError("Mismatched or modified dataset preparation")
    from contextlib import nullcontext
    from itertools import islice

    history = folder / "history.jsonl"
    compact = key == "longmemeval-v2"
    if compact and digest(history) != info["history_sha256"]:
        raise ValueError("Modified trajectory store")
    with (
        path.open(encoding="utf-8") as f,
        history.open("rb") if compact else nullcontext() as stream,
    ):
        for row in islice(map(json.loads, f), limit):
            if compact:
                row = expand(row, stream)
            validate(row, mode)
            yield row["user"], row["sessions"]
