"""Record the Python process that actually performs the replay."""

import os
import platform
import sqlite3
import sys
from importlib.metadata import distribution, distributions
from pathlib import Path

import octop_memory


def environment():
    dist = distribution("octop-memory")
    expected = os.environ.get("MEMORY_EVAL_EXPECTED_VERSION")
    wheel = os.environ.get("MEMORY_EVAL_WHEEL_SHA256")
    if expected and (dist.version != expected or octop_memory.__version__ != expected):
        raise ValueError("实际加载的 octop-memory 与选定版本不一致")
    if wheel:
        loaded = Path(octop_memory.__file__).resolve()
        package = dist.locate_file("octop_memory/__init__.py").resolve()
        if loaded != package or not loaded.is_relative_to(Path(sys.prefix).resolve()):
            raise ValueError("记忆库未从选定的独立环境加载")
    return {
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "packages": {d.name: d.version for d in distributions() if d.name},
        "octop_memory": dist.version,
        "wheel_sha256": wheel,
    }
