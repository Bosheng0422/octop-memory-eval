"""Small numeric progress events for dashboard workers. Never send prompts or answers."""

import json
import os
import sys
from collections import Counter
from functools import lru_cache
from itertools import islice

MAX_WORKERS = 16
PREFIX = "@memory-eval "
# Set only in isolated replay processes, never in the dashboard or the parent.
_worker_unit = None
_worker_session = 0


def begin_worker(unit):
    global _worker_unit, _worker_session
    _worker_unit, _worker_session = unit, 0


ENABLED = os.environ.get("MEMORY_EVAL_PROGRESS") == "1"


def emit(event, **numbers):
    global _worker_session
    if not ENABLED:
        return
    if _worker_unit is not None:
        if event == "ingest":
            _worker_session = numbers["session"]
        numbers.update(worker_unit=_worker_unit, worker_session=_worker_session)
    line = PREFIX + json.dumps([event, numbers], separators=(",", ":"))
    if _worker_unit is not None:
        # A single short write to the dashboard pipe keeps different processes'
        # numeric events intact (including model events from the metering layer).
        os.write(1, (line + "\n").encode())
    else:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def workload(folder, limit=0):
    manifest = folder / "manifest.json"
    path = folder / "cases.jsonl"
    if manifest.is_symlink() or path.is_symlink():
        raise ValueError("不读取符号链接文件")
    history = folder / "history.jsonl"
    if history.is_symlink():
        raise ValueError("不读取符号链接文件")
    return _count(
        folder,
        limit,
        manifest.stat().st_mtime_ns,
        path.stat().st_mtime_ns,
        history.stat().st_mtime_ns if history.is_file() else None,
    )


@lru_cache(maxsize=64)
def _count(folder, limit, manifest_version, cases_version, history_version):
    """Count the requested prefix, not the size of the entire source corpus."""
    info = json.loads((folder / "manifest.json").read_bytes())
    if not 0 <= limit <= info["units"]:
        raise ValueError("评测单元数超出范围")
    units = limit or info["units"]
    counts = info["counts"]
    if units == info["units"] and "sessions" in counts:
        return dict(
            units=units,
            sessions=counts["sessions"],
            turns=counts.get("turns", 0),
            queries=counts.get("queries", 0),
        )
    sessions = turns = queries = 0
    offsets = Counter()
    with (folder / "cases.jsonl").open("rb") as f:
        for line in islice(f, units):
            row = json.loads(line)
            if "trajectory_ids" in row:  # compact LongMemEval-V2 history index
                sessions += len(row["trajectory_ids"])
                offsets.update(row["offsets"])
                queries += 1
            else:
                sessions += len(row["sessions"])
                for s in row["sessions"]:
                    turns += len(s["dialogue"])
                    queries += len(s["questions"])
    if offsets:
        with (folder / "history.jsonl").open("rb") as source:
            for offset, repeats in sorted(offsets.items()):
                source.seek(offset)
                _, messages = json.loads(source.readline())
                turns += len(messages) * repeats
    return dict(units=units, sessions=sessions, turns=turns, queries=queries)


def replay_workload(out, info):
    if "workload" in info:
        return info["workload"]
    # Older manifests did not record question counts. Stream one session at a time.
    sessions = queries = turns = units = 0
    previous = None
    with (out / "replay.jsonl").open("rb") as f:
        for line in f:
            row = json.loads(line)
            sessions += 1
            queries += len(row["questions"])
            turns += row["trace"]["raw"]["count"]
            units += row["user"] != previous
            previous = row["user"]
    return dict(units=units, sessions=sessions, turns=turns, queries=queries)
