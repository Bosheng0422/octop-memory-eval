# 从源运行复制历史记忆和答案，建立独立的腾讯云续跑目录。

"""Create a cloud grading checkpoint from a stopped local HaluMem run."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_evals.core.paths import ROOT
from memory_evals.halumem.store import (
    LABELS,
    metrics,
    save,
    session_path,
    summarize,
)

PROVIDER = "tencent-tokenhub"
TRACE_PREFIX = "halumem_eval/session/"


def tencent_config(source_config, model="hy4-flash"):
    if not isinstance(model, str) or not model.strip():
        raise ValueError("A Tencent model ID is required")
    fixed = (
        "data_sha256",
        "data_revision",
        "rubric_revision",
        "octop_memory_version",
        "user_indices",
        "schema_version",
        "extraction_budget",
    )
    result = {key: source_config[key] for key in fixed}
    if "native_defaults" in source_config:
        result["native_defaults"] = source_config["native_defaults"]
    result.update(provider=PROVIDER, model_digests={})
    for role in ("extractor", "reader", "judge"):
        result[role] = model
        result[role + "_provider"] = PROVIDER
    return result


@contextmanager
def _lock(path, *, create=False):
    # The runner holds an exclusive flock for its entire run.
    with path.open("a" if create else "rb") as handle:
        mode = fcntl.LOCK_EX if create else fcntl.LOCK_SH
        try:
            fcntl.flock(handle, mode | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"An active process holds {path}") from exc
        yield


def _backup(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temporary:
        # Read a private, stopped copy so SQLite can reconstruct WAL/checkpoint
        # files without creating or modifying sidecars beside the original.
        copy = Path(temporary) / source.name
        shutil.copyfile(source, copy)
        for suffix in ("-wal", "-journal"):
            sidecar = Path(str(source) + suffix)
            if sidecar.exists():
                shutil.copyfile(sidecar, str(copy) + suffix)
        with (
            closing(sqlite3.connect(copy.as_uri() + "?mode=ro", uri=True)) as src,
            closing(sqlite3.connect(target)) as dst,
        ):
            src.backup(dst)
            if dst.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise ValueError(f"SQLite integrity check failed for {source}")
            rows = dst.execute(
                "SELECT key, value FROM eval_meta WHERE key GLOB ?",
                (TRACE_PREFIX + "*",),
            )
            return {
                key.removeprefix(TRACE_PREFIX): json.loads(value) for key, value in rows
            }


def _model_origin(config, role):
    model = config[role]
    origin = {
        "provider": config.get(role + "_provider", config["provider"]),
        "model": model,
    }
    digest = config.get("model_digests", {}).get(model)
    if digest:
        origin["model_digest"] = digest
    return origin


def _copy_user(source, stage, user, config):
    # 同时搬运数据库和会话快照，源会话的进度用于判断哪些阶段可直接复用。
    ui = user["index"]
    if type(ui) is not int or ui < 0:
        raise ValueError(f"Invalid user index {ui!r}")
    relative_db = Path("users") / str(ui) / "memory.sqlite"
    traces = (
        _backup(source / relative_db, stage / relative_db)
        if (source / relative_db).is_file()
        else {}
    )
    for si, row in enumerate(user["sessions"]):
        sid = row["session_id"]
        if row["index"] != si or sid != f"{user['uuid']}/s{si}":
            raise ValueError(f"Unexpected session identity for user {ui}: {sid}")
        path = session_path(source, ui, si)
        trace = traces.pop(sid, None)
        if not path.exists():
            if (
                row["status"] != "pending"
                or row["answered"]
                or row["atom_count"] is not None
                or trace is not None
            ):
                raise ValueError(f"Missing committed session document {path}")
            row.update(
                source_status="pending", graded=0, grades=dict.fromkeys(LABELS, 0)
            )
            continue
        doc = json.loads(path.read_bytes())
        if doc["session_id"] != sid or doc["index"] != si:
            raise ValueError(f"Session identity mismatch in {path}")
        if doc["memory"] is not None and doc["memory"] != trace:
            raise ValueError(
                f"Saved extraction differs from SQLite checkpoint in {path}"
            )
        # Ingest commits its DB transaction before the runner saves session JSON.
        if trace is not None:
            doc["memory"] = trace
            doc.setdefault("memory_provenance", _model_origin(config, "extractor"))
        for question in doc["questions"]:
            question["grade"] = None
            question.pop("lexical", None)
            if question["prediction"] is not None:
                question.setdefault(
                    "prediction_provenance", _model_origin(config, "reader")
                )
        answered = sum(q["prediction"] is not None for q in doc["questions"])
        all_answered = answered == len(doc["questions"])
        if (answered and trace is None) or (
            doc["status"] == "complete" and (trace is None or not all_answered)
        ):
            raise ValueError(f"Incomplete saved history in {path}")
        doc["source_status"] = doc["status"]
        if trace is None:
            doc["status"] = "pending"
        elif all_answered:
            doc["status"] = "awaiting_grade"
        else:
            doc["status"] = "running"
        save(session_path(stage, ui, si), doc)
        user["sessions"][si] = {
            **summarize(doc),
            "source_status": doc["source_status"],
            "graded": 0,
        }
    if traces:
        raise ValueError(f"Unexpected SQLite session checkpoint for user {ui}")


def prepare(source: Path, target: Path, *, model="hy4-flash"):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Source and target must be separate report directories")
    target.parent.mkdir(parents=True, exist_ok=True)
    with (
        _lock(target.parent / f".{target.name}.prepare.lock", create=True),
        _lock(source / ".writer.lock"),
    ):
        raw = (source / "manifest.json").read_bytes()
        original = json.loads(raw)
        if original["status"] not in {"paused", "interrupted", "complete"}:
            raise ValueError("Stop the source run before preparing a cloud checkpoint")
        config = original["config"]
        if config["provider"] != "ollama-local":
            raise ValueError("The source checkpoint must be a local Ollama run")
        cloud = tencent_config(config, model)
        migration = {
            "source_run": str(source),
            "source_manifest_sha256": hashlib.sha256(raw).hexdigest(),
            "source_status": original["status"],
            "source_config": config,
        }
        if target.exists():
            if (
                not (target / ".writer.lock").is_file()
                or not (target / "manifest.json").is_file()
            ):
                raise ValueError(
                    f"Target exists without a prepared checkpoint: {target}"
                )
            with _lock(target / ".writer.lock"):
                existing = json.loads((target / "manifest.json").read_bytes())
                if (
                    existing.get("migration") != migration
                    or existing.get("config") != cloud
                ):
                    raise ValueError(f"Target contains a different run: {target}")
                return existing
        with TemporaryDirectory(dir=target.parent, prefix=f".{target.name}.") as temp:
            # 在临时目录组装完整续跑状态，最后一次性发布目标目录。
            stage = Path(temp) / "report"
            stage.mkdir()
            (stage / ".writer.lock").touch()
            users = original["users"]
            for user in users:
                _copy_user(source, stage, user, config)
            now = datetime.now(UTC).isoformat(timespec="seconds")
            manifest = {
                "dataset": original["dataset"],
                "started_at": now,
                "updated_at": now,
                "status": "awaiting_credentials",
                "config": cloud,
                "migration": migration,
                "users": users,
                "metrics": {**metrics(users), "graded": 0},
            }
            save(stage / "manifest.json", manifest)
            os.rename(stage, target)
            return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "reports/medium-user0")
    parser.add_argument(
        "--target", type=Path, default=ROOT / "reports/medium-user0-tencent"
    )
    parser.add_argument("--model", default="hy4-flash")
    args = parser.parse_args()
    result = prepare(args.source, args.target, model=args.model)
    print(f"{args.target}: {result['status']}, {json.dumps(result['metrics'])}")


if __name__ == "__main__":
    main()
