"""Bootstrap the same PersonaMem V1 32K split on a fresh eval checkout."""

import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from memory_evals.core.files import digest, dump
from memory_evals.core.paths import ROOT
from memory_evals.datasets.personamem import LEGACY_SHA256
from memory_evals.datasets.prepare import prepare_one

REVISION = "a8076d5608c93ba2a28983cd78aa99b01a163ae7"
BASE = f"https://huggingface.co/datasets/bowen-upenn/PersonaMem-v1/resolve/{REVISION}"
FILES = {
    "questions_32k.csv": "cccd34cf53e0bc4d9536c04cff5ca045156d9a4e227e83327112482840bbc93c",
    "shared_contexts_32k.jsonl": "217247ebfec9e8442fc53570c795ab69f21aad08745f7de78d9beab51b122d4a",
}
CASES_SHA256 = "20b16721b59429044692a88fa39720483a903b56c78140f4db6b70488b45190b"


def ensure_source(path, sha256):
    if path.exists():
        if digest(path) != sha256:
            raise ValueError(f"Unexpected SHA-256, keeping existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        print(f"Downloading {path.name} from PersonaMem-v1 @ {REVISION}", flush=True)
        with (
            urlopen(f"{BASE}/{path.name}", timeout=60) as src,
            staged.open("xb") as dst,
        ):
            copyfileobj(src, dst)
        if digest(staged) != sha256:
            raise ValueError(f"Download failed SHA-256 verification: {path.name}")
        staged.rename(path)


def check_prepared(folder):
    info = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (
        info["dataset"] != "personamem"
        or info["mode"] not in ("context", "mcq")
        or info["subset"] != "32k"
        or info["units"] != 589
        or info["sha256"] not in (CASES_SHA256, LEGACY_SHA256)
        or digest(folder / "cases.jsonl") != info["sha256"]
    ):
        raise ValueError(f"Expected the complete PersonaMem V1 32K split in {folder}")


def setup(datasets):
    raw = datasets / "raw"
    target = datasets / "prepared/personamem"
    if target.exists():
        check_prepared(target)
    else:
        for name, sha256 in FILES.items():
            ensure_source(raw / "data/PersonaMem-v1" / name, sha256)
        # Publish only a complete split. Do not rewrite any multi-dataset index.
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            info = prepare_one(raw, "personamem", Path(tmp), limit=None)
            staged = Path(tmp) / "personamem"
            dump(staged / "manifest.json", {**info, "dataset_revision": REVISION})
            check_prepared(staged)
            staged.rename(target)
    print(f"PersonaMem V1 32K · 589 questions · {target}")


if __name__ == "__main__":
    setup(ROOT / "datasets")
