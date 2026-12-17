"""Read existing runner artifacts without importing corpora or rebuilding scores."""

import hashlib
import json
import re
from contextlib import nullcontext
from functools import lru_cache
from itertools import islice

from memory_evals.datasets.catalog import PROFILES


def read(path):
    if path.is_symlink():
        raise ValueError("不读取符号链接文件")
    return json.loads(path.read_bytes())


def unit_ids(path, limit=None):
    """Read only the ordered unit identities from prepared cases or legacy replays."""
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("不读取符号链接文件")
    stat = path.stat()
    return list(_unit_ids(path, limit, stat.st_mtime_ns, stat.st_size))


@lru_cache(maxsize=128)
def _unit_ids(path, limit, stamp, size):
    ids = []
    decoder = json.JSONDecoder()
    with path.open("rb") as rows:
        for line in islice(rows, limit):
            if not line.endswith(b"\n") and path.name == "replay.jsonl":
                break
            # The writer puts user first. Skip decoding large message/trace bodies.
            match = re.match(rb'\s*\{\s*"user"\s*:\s*', line)
            try:
                if not match:
                    raise ValueError
                uid, _ = decoder.raw_decode(
                    line[match.end() : match.end() + 512].decode("utf-8", "ignore")
                )
            except ValueError:
                uid = json.loads(line)["user"]
            if not isinstance(uid, (str, int)):
                raise ValueError("无效的评测单元 ID")
            if not ids or ids[-1] != uid:
                ids.append(uid)
    return tuple(ids)


def datasets(root):
    result = []
    for key, profile in PROFILES.items():
        folder = root / "datasets/prepared" / key
        row = dict(
            key=key,
            name=profile.source,
            subset=profile.subset,
            mode=profile.mode,
            boundary=profile.boundary,
            note=profile.note,
            ready=False,
            counts={},
        )
        try:
            info = read(folder / "manifest.json")
            name = "tasks.jsonl" if profile.mode == "task" else "cases.jsonl"
            if (
                info["dataset"] == key
                and profile.accepts_mode(info["mode"])
                and info["file"] == name
                and not folder.is_symlink()
                and not (folder / name).is_symlink()
                and (folder / name).is_file()
                and (folder / name).stat().st_size > 0
                and type(info["units"]) is int
                and info["units"] > 0
                and (key != "longmemeval-v2" or (folder / "history.jsonl").is_file())
            ):
                row.update(
                    ready=True,
                    counts=info.get("counts", {}),
                    units=info["units"],
                    sha256=info.get("sha256"),
                    history_sha256=info.get("history_sha256"),
                    limit=info.get("limit"),
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass
        result.append(row)
    return result


def run_folder(root, run_id):
    match = re.fullmatch(r"(runs|reports)/([\w][\w.-]*)", run_id)
    if not match:
        raise ValueError("无效的运行编号")
    path = root / run_id
    if path.parent.is_symlink() or path.is_symlink() or not path.is_dir():
        raise FileNotFoundError
    return path


def has_boundaries(path):
    return all(
        (path / name).is_file() and not (path / name).is_symlink()
        for name in ("resume.json", "replay.jsonl")
    )


@lru_cache(maxsize=32)
def _committed(path, stamp, size):
    # Progress is throttled. A killed worker may have flushed newer rows.
    with path.open("rb") as rows:
        return sum(line.endswith(b"\n") for line in rows)


def committed_sessions(folder):
    path = folder / "replay.jsonl"
    if path.is_symlink():
        raise ValueError("不读取符号链接文件")
    stat = path.stat()
    return _committed(path, stat.st_mtime_ns, stat.st_size)


def describe(root, run_id):
    path = run_folder(root, run_id)
    qa = path.parent.name == "reports"
    meta = read(path / "manifest.json")
    summary_path = path / "summary.json"
    stamp = (path / "manifest.json").stat().st_mtime
    if qa:
        if meta.get("dataset") != "HaluMem-Medium":
            raise FileNotFoundError
        data = meta["metrics"]
        config = meta["config"]
        return dict(
            id=run_id,
            name=path.name,
            dataset="halumem",
            qa=True,
            mode="qa",
            system="octop",
            status=meta["status"],
            timestamp=meta.get("updated_at"),
            mtime=stamp,
            extractor=config.get("extractor"),
            judge=config.get("judge"),
            version=config.get("octop_memory_version"),
            reader=config.get("reader"),
            sessions=data.get("completed_sessions", 0),
            queries=data["question_count"],
            grades=data.get("grades", {}),
            extraction=data.get("extraction"),
            native_defaults=config.get("native_defaults"),
        )
    key = meta["dataset"]
    if key not in PROFILES or not (path / "replay.jsonl").is_file():
        raise FileNotFoundError
    summary = read(summary_path) if summary_path.is_file() else {}
    support = summary.get("context", {}).get("sufficiency", {})
    system = meta.get("system", {})
    return dict(
        id=run_id,
        name=path.name,
        qa=False,
        dataset=key,
        mode="context"
        if key == "personamem" and summary and not summary.get("mcq_accuracy")
        else PROFILES[key].mode,
        k=meta.get("k"),
        k_source=meta.get("k_source"),
        native_defaults=system.get("native_defaults"),
        overrides=meta.get("overrides"),
        extraction=meta.get("extraction"),
        extractor_usage=meta.get("extractor_usage"),
        units=meta.get("workload", {}).get("units")
        or len(meta.get("unit_ids") or [])
        or None,
        workers=meta.get("workers"),
        score_workers=summary.get("score_workers"),
        sessions=meta.get("sessions"),
        checkpoints=bool(meta.get("checkpoints")),
        can_resume=has_boundaries(path),
        resumed_from=meta.get("resumed_from"),
        mtime=summary_path.stat().st_mtime if summary else stamp,
        status="complete" if summary or PROFILES[key].mode == "trace" else "replayed",
        system=system.get("name", "octop"),
        version=meta.get("octop_memory") or system.get("octop_memory"),
        environment=meta.get("environment"),
        extractor=meta.get("extractor"),
        judge=summary.get("judge"),
        reader=summary.get("reader"),
        mcq_accuracy=summary.get("mcq_accuracy"),
        rescored_from=meta.get("rescored_from"),
        queries=summary.get("queries", meta.get("workload", {}).get("queries")),
        has_log=(path / "progress.log").is_file(),
        support=support,
        hit=summary.get("recall", {}).get("hit_at_k", {}),
    )


def saved_job(root, run_id):
    path = run_folder(root, run_id)
    if not (path / "progress.json").is_file():
        # A CLI worker does not have a dashboard process to write progress.json.
        error_file = path / "extraction.json"
        if not error_file.is_file() or (path / "manifest.json").is_file():
            return None
        err = read(error_file)
        if err.get("dataset") not in PROFILES or not err.get("octop_memory"):
            return None
        return dict(
            run=run_id,
            status="interrupted",
            dataset=err["dataset"],
            system="octop",
            version=err["octop_memory"],
            k=err.get("k"),
            models={"extractor": err.get("extractor")},
            sessions=committed_sessions(path),
            started=error_file.stat().st_mtime,
        )
    state = read(path / "progress.json")
    if state["run"] != run_id or state["dataset"] not in PROFILES:
        raise ValueError("进度与运行目录不匹配")
    if state["status"] in ("running", "stopping"):
        state["status"] = "interrupted"
        state["message"] = "当前服务未跟踪该进程，以下是最后一次写入的进度"
    return state


def snapshot(root, job):
    """Offer only flushed sessions before the runner writes its final manifest."""
    if not job or job["status"] == "done":
        return None
    if not (root / job["run"]).is_dir():
        return None
    path = run_folder(root, job["run"])
    if (path / "manifest.json").is_file():
        return None
    error_file = path / "extraction.json"
    interrupted = read(error_file) if error_file.is_file() else {}
    ready = job["status"] not in ("running", "stopping") and has_boundaries(path)
    saved = committed_sessions(path) if ready else job["sessions"]
    version = job.get("version")
    header = read(path / "resume.json") if ready else {}
    system = header.get("system", {})
    if not version:
        version = system.get("octop_memory")
    mode = header.get("model", {}).get("reasoning", job.get("reasoning"))
    return dict(
        version=version,
        can_resume=ready,
        native_defaults=system.get("native_defaults"),
        overrides={"reasoning": mode} if mode and mode != "inherit" else {},
        reasoning=mode,
        planned_sessions=job.get("total", {}).get("sessions"),
        planned_units=job.get("selected_units", job.get("total", {}).get("units")),
        dataset_units=job.get("dataset_units"),
        workers=job.get("workers"),
        extraction=interrupted.get("extraction"),
        extractor_usage=interrupted.get("extractor_usage"),
        id=job["run"],
        name=path.name,
        dataset=job["dataset"],
        qa=False,
        mode=PROFILES[job["dataset"]].mode,
        k=job["k"],
        sessions=saved,
        mtime=job["started"],
        status=job["status"],
        system=job["system"],
        extractor=job["models"].get("extractor"),
        judge=job["models"].get("judge"),
        reader=job["models"].get("reader"),
        support={},
        hit={},
        partial=True,
        has_log=(path / "progress.log").is_file(),
    )


def _with_progress(item, job):
    if (
        job
        and job["run"] == item["id"]
        and job["status"] in ("running", "stopping")
        and item["status"] == "replayed"
    ):
        item.update(
            status=job["status"],
            judge=job["models"].get("judge"),
            reader=job["models"].get("reader"),
        )
    return item


def runs(root, job=None, *, jobs=()):
    live = {j["run"]: j for j in (jobs if job is None else [job])}
    result = []
    for area in ("runs", "reports"):
        for file in (root / area).glob("*/manifest.json"):
            try:
                run_id = f"{area}/{file.parent.name}"
                result.append(_with_progress(describe(root, run_id), live.get(run_id)))
            except (ValueError, KeyError, OSError, TypeError, AttributeError):
                continue  # preparing, partially written or from a different tool
    known = {r["id"] for r in result}
    area = root / "runs"
    for folder in {root / rid for rid in live} | {
        p.parent
        for name in ("progress.json", "extraction.json")
        for p in area.glob("*/" + name)
    }:
        run_id = "runs/" + folder.name
        if run_id in known:
            continue
        try:
            item = snapshot(root, live.get(run_id) or saved_job(root, run_id))
            if item:
                result.append(item)
        except (ValueError, KeyError, OSError, TypeError, AttributeError):
            continue
    return sorted(result, key=lambda r: r["mtime"], reverse=True)


def _qa_paths(folder, meta):
    for user in meta["users"]:
        ui = int(user["index"])
        for session in user["sessions"]:
            index = int(session["index"])
            path = folder / f"users/{ui}/sessions/{index}.json"
            if path.is_file() and path.resolve().is_relative_to(folder.resolve()):
                yield path


def _rows(folder, qa, scored, limit):
    if qa:
        for path in _qa_paths(folder, read(folder / "manifest.json")):
            data = read(path)
            if data.get("memory") or data.get("questions"):
                yield path, normalize_qa(data), {}
        return
    replay, scores = folder / "replay.jsonl", folder / "scores.jsonl"
    if replay.is_symlink() or scores.is_symlink():
        raise ValueError("不读取符号链接文件")
    with (
        replay.open("rb") as src,
        scores.open("rb") if scored else nullcontext() as grades,
    ):
        count = 0
        while limit is None or count < limit:
            offset = (src.tell(), grades.tell() if grades else 0)
            line = src.readline()
            if not line:
                break
            row = json.loads(line)
            grade = json.loads(grades.readline()) if grades else {}
            if grades and (
                grade["user"] != row["user"]
                or grade["session"] != row["trace"]["session_id"]
                or [q["id"] for q in row["questions"]]
                != [q["id"] for q in grade["questions"]]
            ):
                raise ValueError("判分与回放记录不匹配")
            yield offset, row, grade
            count += 1
        if grades and grades.readline():
            raise ValueError("存在多余判分记录")


def normalize_qa(data):
    trace = data.get("memory") or {
        "session_id": data["session_id"],
        "raw": {"events": data.get("dialogue", [])},
    }
    return {
        "trace": trace,
        "questions": data.get("questions", []),
        "points": data.get("memory_points", []),
        "user": data["session_id"].split("/")[0],
    }


def verdict(q, score):
    grade = q.get("grade") or {}
    if grade.get("label"):
        return grade["label"]
    if "mcq" in score:
        choice = score["mcq"]
        if choice["predicted_answer"] is None:
            return "unparsed"
        return "Correct" if choice["correct"] else "Incorrect"
    support = score.get("sufficiency")
    if support is not None:
        return {True: "supported", False: "unsupported", None: "invalid"}[
            support.get("supported")
        ]
    evidence = score.get("evidence", [])
    if evidence:
        values = [e["recall"]["score"] for e in evidence]
        if None not in values:
            return "hit" if 2 in values else "miss"
    return "unrated"


@lru_cache(maxsize=5)
def _index(folder, qa, scored, signature, limit):
    # Only keep small summaries and byte offsets, never the full JSONL traces.
    sessions, questions, offsets = [], [], []
    for i, (offset, row, score) in enumerate(_rows(folder, qa, scored, limit)):
        offsets.append(offset)
        t = row["trace"]
        raw = t.get("raw", {})
        extraction = t.get("extraction") or {}
        promotion = extraction.get("promotion") or {}
        sessions.append(
            dict(
                n=i,
                extraction_failed=bool(extraction.get("failure_reason")),
                promoted=promotion.get("promoted"),
                conflicts=promotion.get("conflicts"),
                input_sha256=t.get("input_sha256"),
                id=t["session_id"],
                user=row["user"],
                raw=raw.get("count", len(raw.get("events", []))),
                candidates=len(t.get("candidates", [])),
                atoms=len(t.get("atoms", [])),
                episodes=len(t.get("episodes", [])),
                decisions=len(t.get("decisions", [])),
                queries=len(row["questions"]),
                active=t.get("active_atom_count"),
            )
        )
        for j, q in enumerate(row["questions"]):
            grade = score["questions"][j] if score else {}
            questions.append(
                dict(
                    n=i,
                    j=j,
                    question=str(q.get("question", ""))[:350],
                    kind=q.get("kind") or q.get("question_type", ""),
                    status=verdict(q, grade),
                    alignment=hashlib.sha256(
                        json.dumps(
                            [
                                row["user"],
                                t["session_id"],
                                q.get("id", q.get("index", j)),
                                q.get("question"),
                                q.get("answer"),
                                q.get("evidence"),
                                q.get("options"),
                                grade.get("mcq", {}).get("correct_answer"),
                                grade.get("mcq", {}).get("basic_profile"),
                            ],
                            ensure_ascii=False,
                            sort_keys=True,
                        ).encode()
                    ).hexdigest(),
                    id=q.get("id", j),
                    latency=q.get("latency_ms"),
                )
            )
    return sessions, questions, offsets


def inspect_run(root, run_id, session=None, job=None):
    path = run_folder(root, run_id)
    if not (path / "manifest.json").is_file() and (not job or job["run"] != run_id):
        job = saved_job(root, run_id)
    partial = snapshot(root, job) if job and job["run"] == run_id else None
    item = partial or _with_progress(describe(root, run_id), job)
    if partial and not partial["sessions"]:
        if session is not None:
            raise FileNotFoundError
        return dict(run=item, sessions=[], questions=[])
    qa = item["qa"]
    scored = not partial and not qa and (path / "summary.json").is_file()
    watch = [] if partial else ["manifest.json"]
    if not qa and not partial:
        watch.append("replay.jsonl")
    if scored:
        watch += ["scores.jsonl", "summary.json"]
    index = _index(
        path,
        qa,
        scored,
        tuple((path / name).stat().st_mtime_ns for name in watch),
        partial["sessions"] if partial else None,
    )
    sessions, questions, offsets = index
    if session is None:
        result = dict(run=item, sessions=sessions, questions=questions)
        if scored:
            summary = read(path / "summary.json")
            result["metrics"] = {
                k: summary.get(k)
                for k in (
                    "storage",
                    "recall",
                    "context",
                    "excluded",
                    "judge_usage",
                    "reader_usage",
                    "mcq_accuracy",
                    "mcq_by_kind",
                    "protocol",
                    "reused_sufficiency",
                    "unit",
                )
            }
        return result
    if not 0 <= session < len(offsets):
        raise FileNotFoundError
    offset = offsets[session]
    if qa:
        return normalize_qa(read(offset))
    row = {}
    for filename, pos in zip(["replay.jsonl", "scores.jsonl"], offset, strict=True):
        if filename == "scores.jsonl" and not scored:
            continue
        f = path / filename
        if f.is_symlink():
            raise FileNotFoundError
        with f.open("rb") as stream:
            stream.seek(pos)
            record = json.loads(stream.readline())
            if filename == "replay.jsonl":
                row.update(record)
            else:
                row["score"] = record
    return row
