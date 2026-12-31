"""Branch an Octop replay at a committed session boundary, never in place."""

import gzip
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_evals.core.files import digest


def read_header(source):
    path = source / "resume.json"
    rows = source / "replay.jsonl"
    if (
        source.is_symlink()
        or path.is_symlink()
        or rows.is_symlink()
        or not path.is_file()
        or not rows.is_file()
    ):
        raise ValueError("Resume unavailable: missing session checkpoints")
    header = json.loads(path.read_bytes())
    if header.get("version") != 1 or header["system"]["name"] != "octop":
        raise ValueError("Resume unavailable: unsupported checkpoint format")
    return header


def header_for(info):
    # Credentials, pricing and judge changes do not change the memory state.
    spec = info.get("models", {}).get("extractor", {})
    return dict(
        version=1,
        dataset=info["dataset"],
        sha256=info["sha256"],
        limit_users=info["limit_users"],
        limit_sessions=info["limit_sessions"],
        k=info["k"],
        k_source=info["k_source"],
        system=info["system"],
        model={
            key: spec.get(key)
            for key in (
                "provider",
                "model",
                "model_heavy",
                "endpoint_id",
                "temperature",
                "max_tokens",
                "constrain_ids",
                *(("reasoning",) if "reasoning" in spec else ()),
            )
        },
    )


def boundary(folder, index):
    return folder / "checkpoints" / f"{index}.after.sqlite.gz"


def save_boundary(system, folder, index):
    dest = boundary(folder, index)
    dest.parent.mkdir(exist_ok=True)
    # Take a SQLite backup first so WAL contents are included. Publish the
    # compressed snapshot before the corresponding line becomes visible.
    with TemporaryDirectory(dir=dest.parent) as scratch:
        db = Path(scratch) / "session.sqlite"
        system.checkpoint(db)
        tmp = db.with_suffix(".gz")
        with db.open("rb") as src, gzip.open(tmp, "wb", compresslevel=1) as dst:
            shutil.copyfileobj(src, dst)
        tmp.replace(dest)
    return digest(dest)


def signature(unit, uid, session, row):
    payload = json.dumps([unit, uid, session, row], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _copy(source, out, path, expected):
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Resume checkpoint missing")
    dest = out / path.relative_to(source)
    dest.parent.mkdir(exist_ok=True)
    shutil.copyfile(path, dest)
    if digest(dest) != expected:
        raise ValueError("Resume checkpoint hash mismatch")


class Resume:
    """Consume old rows in order, invalidating the target unit's suffix only."""

    def __init__(self, source, start):
        self.source = source
        self.start = start
        self.target_unit = None
        self.reused = 0
        self.header = read_header(source)

    def take(self, stream, out, index, unit, uid, session, last):
        line = stream.readline()
        if index + 1 == self.start:
            self.target_unit = unit
        if unit == self.target_unit:
            return None
        if not line.endswith(b"\n"):
            if self.target_unit is None:
                raise ValueError("Resume unavailable: incomplete prefix")
            # A later independent unit may itself have been interrupted.
            return None
        row = json.loads(line)
        expected = row.pop("resume_sha256", None)
        if expected != signature(unit, uid, session, row):
            raise ValueError("Resume session mismatch")
        row["resume_sha256"] = expected
        if not last:
            _copy(self.source, out, boundary(self.source, index), row["after_sha256"])
        if session["questions"]:
            path = self.source / "checkpoints" / f"{index}.sqlite"
            _copy(self.source, out, path, row["checkpoint_sha256"])
        self.reused += 1
        return row
