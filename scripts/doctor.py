"""Check the installed eval environment without contacting model providers."""

import sqlite3
import sys
from importlib.metadata import distribution
from pathlib import Path

import octop_memory
from octop_memory.ports.llm import NoopLLMClient

from memory_evals.systems.octop.adapter import OctopMemorySystem


def check_memory():
    dist = distribution("octop-memory")
    loaded = Path(octop_memory.__file__).resolve()
    installed = Path(dist.locate_file("octop_memory/__init__.py")).resolve()
    print(f"Python {sys.version.split()[0]} · {sys.executable}")
    print(f"octop-memory {dist.version} · {loaded}")
    if loaded != installed or not loaded.is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit(
            "octop-memory is loaded from outside its installed package. "
            "Check PYTHONPATH and editable installs, then run make setup."
        )


def main():
    import duckdb

    check_memory()
    with OctopMemorySystem(NoopLLMClient()) as system:
        system.reset("doctor")
    print(f"SQLite {sqlite3.sqlite_version} · DuckDB {duckdb.__version__} · OK")


if __name__ == "__main__":
    main()
