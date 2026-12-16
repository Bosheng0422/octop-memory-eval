"""Real process workers, SQLite histories and resume with a local scripted LLM."""

import json
import os
import tempfile
import time
import unittest
from functools import partial
from pathlib import Path

from memory_evals.core.files import digest, dump
from memory_evals.core.system import ExtractionUnavailable
from memory_evals.providers.metering import MeteredLLMClient
from memory_evals.runner.replay import replay
from memory_evals.runner.resume import boundary
from memory_evals.systems.octop.adapter import OctopMemorySystem
from tests.fixtures import read, scripted_extraction
from tests.test_resume import rows, unit


class ScriptedModel:
    model = "fixture"
    last_usage = dict(prompt_tokens=12, completion_tokens=3)

    def call_llm(self, prompt, **options):
        return scripted_extraction(prompt, seen=[])


class IsolatedSystem(OctopMemorySystem):
    def __init__(self, markers=None, fail=False):
        super().__init__(MeteredLLMClient(ScriptedModel()))
        self.markers = markers
        self.fail = fail

    def reset(self, unit_id):
        super().reset(unit_id)
        self.uid = unit_id
        if self.markers:
            (self.markers / unit_id).write_text(str(os.getpid()))
            if unit_id == "first":
                deadline = time.monotonic() + 12
                while not (self.markers / "second").exists():
                    if time.monotonic() > deadline:
                        raise RuntimeError("Both units must run at once")
                    time.sleep(0.01)

    def add_session(self, session_id, dialogue):
        if self.fail and self.uid == "second" and session_id == "batch1":
            raise ExtractionUnavailable(dict(failure_reason="network", requests=[]))
        return super().add_session(session_id, dialogue)


class ParallelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        path = self.data / "cases.jsonl"
        path.write_text(
            "".join(
                json.dumps(unit(name, n)) + "\n"
                for name, n in [("first", 3), ("second", 2), ("third", 1)]
            )
        )
        dump(
            self.data / "manifest.json",
            dict(
                dataset="personamem",
                mode="context",
                sha256=digest(path),
                units=3,
                counts={},
            ),
        )
        self.out = self.root / "out"

    def run_workers(self, fail=False):
        factory = partial(IsolatedSystem, self.root, fail=fail)
        replay(
            "personamem",
            self.data,
            self.out,
            factory(),
            limit_users=None,
            limit_sessions=None,
            workers=2,
            system_factory=factory,
            checkpoints=True,
        )

    def test_parallel_order_metering_checkpoints_and_serial_resume(self):
        self.run_workers()
        self.assertNotEqual(
            (self.root / "first").read_text(), (self.root / "second").read_text()
        )
        meta = read(self.out / "manifest.json")
        self.assertEqual(meta["unit_ids"], ["first", "second", "third"])
        self.assertEqual(
            meta["workload"], dict(units=3, sessions=6, turns=6, queries=6)
        )
        usage = meta["extractor_usage"]
        self.assertGreaterEqual(usage["calls"], 6)
        self.assertEqual(usage["total_tokens"], 15 * usage["calls"])
        self.assertEqual(usage["calls"], meta["extraction"]["model_calls"])
        result = rows(self.out)
        self.assertEqual(
            [r["user"] for r in result], ["first"] * 3 + ["second"] * 2 + ["third"]
        )
        self.assertEqual(
            [r["trace"]["active_atom_count"] for r in result], [1, 2, 3, 1, 2, 1]
        )
        self.assertEqual(result[3]["after_sha256"], digest(boundary(self.out, 3)))
        self.assertEqual(
            result[4]["checkpoint_sha256"], digest(self.out / "checkpoints/4.sqlite")
        )
        dest = self.root / "resume"
        replay(
            "personamem",
            self.data,
            dest,
            IsolatedSystem(),
            limit_users=None,
            limit_sessions=None,
            resume_from=self.out,
            from_session=5,
        )
        new = rows(dest)
        self.assertEqual(new[:4], result[:4])
        self.assertEqual(new[5], result[5])
        self.assertEqual(new[4]["trace"]["active_atom_count"], 2)
        self.assertEqual(read(dest / "manifest.json")["resumed_from"]["unit"], 2)

    def test_failure_preserves_only_contiguous_prefix(self):
        with self.assertRaises(ExtractionUnavailable):
            self.run_workers(fail=True)
        self.assertFalse((self.out / "manifest.json").exists())
        self.assertEqual(
            [r["user"] for r in rows(self.out)], ["first"] * 3 + ["second"]
        )
        error = read(self.out / "extraction.json")
        self.assertEqual((error["unit"], error["session"]), (2, 5))
        self.assertEqual(error["extraction"]["attempted"], 5)
        self.assertFalse(list(self.out.glob(".units-*")))
