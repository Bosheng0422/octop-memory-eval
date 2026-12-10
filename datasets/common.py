"""Only explicit message fields cross the memory boundary."""

import csv
import json
from datetime import datetime, timedelta, timezone
from itertools import islice


def read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def parquet(path, columns, limit=None):
    try:
        import duckdb
    except ImportError as exc:
        raise RuntimeError(
            "Install duckdb (see requirements-data.txt) for Parquet datasets"
        ) from exc
    with duckdb.connect(config={"threads": 2}) as db:
        rel = db.read_parquet(str(path)).project(columns)
        if limit is not None:
            rel = rel.limit(limit)
        names = rel.columns
        for values in rel.fetchall():
            yield dict(zip(names, values, strict=True))


def json_array(path, limit):
    """Stream large flat JSON arrays. Bound memory by one case plus read-ahead."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as f:
        if f.read(1) != "[":
            raise ValueError(f"Expected JSON array at {path.name}")
        buf = ""
        count = 0
        while limit is None or count < limit:
            if not buf:
                buf = f.read(1 << 20)
            buf = buf.lstrip()
            if buf.startswith("]"):
                return
            if count and buf.startswith(","):
                buf = buf[1:].lstrip()
            while True:
                try:
                    item, i = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        raise
                    buf = (buf + chunk).lstrip()
                    if count and buf.startswith(","):
                        buf = buf[1:].lstrip()
            yield item
            buf = buf[i:]
            count += 1


def question(key, text, answer=None, refs=(), kind="default", **extra):
    return dict(
        id=str(key),
        question=text,
        answer=answer,
        kind=kind,
        evidence=list(dict.fromkeys(refs)),
        **extra,
    )


def session(sid, turns, index=0, stamp=None):
    # Deterministic ordering when the upstream history lacks timestamps.
    start = stamp or datetime(2000, 1, 1, tzinfo=timezone.utc) + timedelta(days=index)
    dialogue = []
    for j, t in enumerate(turns):
        if t["role"] not in {"assistant", "user"}:
            continue
        text = t["content"]
        if not text:
            continue
        if not isinstance(text, str):
            raise ValueError(f"Non-text turn in {sid}")
        dialogue.append(
            dict(
                id=str(t.get("id", f"{sid}-t{j}")),
                role=t["role"],
                content=text,
                timestamp=t.get("timestamp")
                or (start + timedelta(seconds=j)).isoformat(),
            )
        )
    return dict(id=str(sid), dialogue=dialogue, points=[], questions=[], excluded={})


def case(uid, sessions, questions=(), **metadata):
    sessions = list(sessions)
    if not sessions:
        raise ValueError(f"No history for {uid}")
    sessions[-1]["questions"].extend(questions)
    return dict(user=str(uid), sessions=sessions, metadata=metadata)


def task(uid, prompt, **metadata):
    return dict(task_id=str(uid), prompt=prompt, metadata=metadata)


def batches(turns, size=24):
    it = iter(turns)
    i = 0
    while batch := list(islice(it, size)):
        yield session(f"batch{i}", batch, i)
        i += 1
