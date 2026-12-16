"""Session-level recovery with real SQLite state and offline model transports."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.metadata import version
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from octop_memory.ports.llm import LLMClientError

from memory_evals.core.files import digest, dump
from memory_evals.core.system import ExtractionUnavailable
from memory_evals.dashboard.artifacts import inspect_run
from memory_evals.dashboard.jobs import Dashboard
from memory_evals.dashboard.tracking import Tracker
from memory_evals.datasets.common import case, question, session
from memory_evals.providers.config import ModelSpec
from memory_evals.providers.factory import build_client
from memory_evals.runner.recall import recall_again
from memory_evals.runner.replay import replay
from memory_evals.runner.resume import boundary
from memory_evals.systems.octop.adapter import OctopMemorySystem
from memory_evals.systems.octop.snapshot import query_checkpoint
from tests.fixtures import read, scripted_extraction
from tests.test_native_octop import completion


def unit(name, count):
    history = [
        session(
            f"batch{i}",
            [dict(role="user", content=f"Project{i} selected the label amber{i}")],
            i,
        )
        for i in range(count)
    ]
    history[0]["questions"].append(
        question("early", "What label did Project0 select?", "amber0")
    )
    return case(name, history, [question("end", "Did Project0 select amber0?", "yes")])


def rows(run):
    return list(map(json.loads, (run / "replay.jsonl").read_text().splitlines()))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.dict("os.environ", OFFLINE_TEST_KEY="fixture"))
        self.root = Path(tmp.name)
        self.data = self.root / "datasets/prepared/personamem"
        self.data.mkdir(parents=True)
        self.source = self.root / "runs/source"
        self.dest = self.root / "runs/dest"
        self.spec = ModelSpec(
            role="extractor",
            provider="tencent-tokenhub",
            model="hy4",
            api_key_env="OFFLINE_TEST_KEY",
        )
        self.seen = []
        self.failure = None
        self.prepare([unit("one", 8)])

    def prepare(self, groups):
        path = self.data / "cases.jsonl"
        path.write_text("".join(json.dumps(g) + "\n" for g in groups))
        dump(
            self.data / "manifest.json",
            dict(
                dataset="personamem",
                mode="context",
                file=path.name,
                sha256=digest(path),
                units=len(groups),
                counts={},
            ),
        )

    def request(self, path, payload):
        prompt = payload["messages"][0]["content"]
        seen = []
        result = scripted_extraction(prompt, seen=seen)
        self.seen.extend(seen)
        if seen == ["batch7"] and self.failure:
            if self.failure == "network":
                raise LLMClientError("HTTP 401")
            return completion("length", "partial")
        return completion("stop", result)

    def run_replay(self, out, start=None, source=None, **kwargs):
        client = build_client(self.spec)
        self.seen.clear()
        with patch.object(client._inner, "_request", side_effect=self.request):
            replay(
                "personamem",
                self.data,
                out,
                OctopMemorySystem(client),
                limit_users=None,
                limit_sessions=None,
                models={"extractor": self.spec},
                checkpoints=not start,
                resume_from=(source or self.source) if start else None,
                from_session=start,
                **kwargs,
            )

    def test_truncated_eighth_session_replaced_with_new_state_and_fresh_recall(self):
        self.failure = "length"
        with self.assertLogs("octop_memory", level="WARNING"):
            self.run_replay(self.source, k=7)
        old = rows(self.source)
        self.assertEqual(old[-1]["trace"]["extraction"]["failure_reason"], "length")
        self.assertTrue(inspect_run(self.root, "runs/source")["run"]["can_resume"])
        (self.source / "scores.jsonl").write_text("old scores\n")
        before = {p: digest(p) for p in self.source.rglob("*") if p.is_file()}
        self.failure = None
        self.run_replay(self.dest, 8)
        self.assertEqual(self.seen, ["batch7"])
        new = rows(self.dest)
        self.assertEqual(old[:7], new[:7])
        self.assertEqual(len(new), 8)
        self.assertEqual(new[-1]["trace"]["active_atom_count"], 8)
        self.assertEqual(len(new[-1]["questions"]), 1)
        self.assertFalse((self.dest / "scores.jsonl").exists())
        self.assertEqual(
            before, {p: digest(p) for p in self.source.rglob("*") if p.is_file()}
        )
        meta = read(self.dest / "manifest.json")
        self.assertEqual(meta["resumed_from"]["reused_sessions"], 7)
        self.assertEqual(meta["extraction"]["failed"], 0)
        self.assertEqual(
            meta["workload"], dict(sessions=8, turns=8, queries=2, units=1)
        )
        self.assertEqual(meta["k"], 7)
        self.assertEqual(
            meta["extractor_usage"]["calls"],
            len(new[-1]["trace"]["extraction"]["requests"]),
        )
        recall_again(self.dest, self.root / "recall", 4, query_checkpoint)
        self.assertEqual(len(rows(self.root / "recall")), 8)
        self.run_replay(self.root / "third", 7, self.dest)
        self.assertEqual(self.seen, ["batch6", "batch7"])

    def test_interruption_and_partial_line_before_eighth_session(self):
        self.failure = "network"
        with (
            self.assertLogs("octop_memory", level="WARNING"),
            self.assertRaises(ExtractionUnavailable),
        ):
            self.run_replay(self.source)
        self.assertFalse((self.source / "manifest.json").exists())
        with (self.source / "replay.jsonl").open("a") as stream:
            stream.write('{"uncommitted":')
        interrupted = inspect_run(self.root, "runs/source")
        self.assertEqual(interrupted["run"]["status"], "interrupted")
        self.assertEqual(interrupted["run"]["version"], version("octop-memory"))
        self.assertEqual(len(interrupted["sessions"]), 7)
        self.failure = None
        self.run_replay(self.dest, 8)
        self.assertEqual(self.seen, ["batch7"])
        self.assertEqual(rows(self.dest)[7]["trace"]["active_atom_count"], 8)
        self.assertEqual(
            read(self.dest / "manifest.json")["extraction"]["attempted"], 8
        )
        self.assertFalse((self.dest / "extraction.json").exists())

    def test_new_unit_starts_empty_and_independent_completed_units_are_reused(self):
        self.prepare([unit("one", 2), unit("two", 2), unit("three", 2)])
        self.run_replay(self.source)
        self.run_replay(self.dest, 3)
        self.assertEqual(self.seen, ["batch0", "batch1"])
        before, after = rows(self.source), rows(self.dest)
        self.assertEqual(after[:2], before[:2])
        self.assertEqual(after[4:], before[4:])
        self.assertEqual(after[2]["trace"]["active_atom_count"], 1)
        self.assertEqual(read(self.dest / "manifest.json")["resumed_from"]["unit"], 2)

    def test_resume_rejects_mixed_reasoning_settings_before_dispatch(self):
        from dataclasses import replace

        from octop_memory.service import MemoryService

        if not getattr(MemoryService, "supports_memory_reasoning", False):
            self.skipTest("requires memory policy")
        self.spec = replace(self.spec, reasoning="high")
        self.run_replay(self.source)
        self.assertEqual(
            json.loads((self.source / "resume.json").read_text())["model"]["reasoning"],
            "high",
        )
        self.spec = replace(self.spec, reasoning="inherit")
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            self.run_replay(self.dest, 8)
        self.assertFalse(self.seen)

    def test_dashboard_resume_reuses_original_reasoning_not_a_browser_override(self):
        from dataclasses import replace

        from octop_memory.service import MemoryService

        if not getattr(MemoryService, "supports_memory_reasoning", False):
            self.skipTest("requires memory policy")
        self.spec = replace(self.spec, reasoning="high")
        self.run_replay(self.source)
        app = Dashboard(self.root)
        app.models["extractor"] = dict(
            model="hy4", provider="tencent-tokenhub", api_key_env="TOKENHUB_API_KEY"
        )
        app.keys["extractor"] = "offline"
        with (
            patch("memory_evals.dashboard.jobs.subprocess.Popen") as popen,
            patch("memory_evals.dashboard.jobs.threading.Thread"),
        ):
            new = app.start(
                dict(
                    action="resume",
                    source="runs/source",
                    from_session=8,
                    reasoning="off",
                )
            )
        args = popen.call_args.args[0]
        cfg = json.loads(Path(args[args.index("--model-config") + 1]).read_text())
        self.assertEqual(new["reasoning"], "high")
        self.assertEqual(cfg["extractor"]["reasoning"], "high")
        self.assertNotIn("reasoning", app.models["extractor"])

    def test_rejects_mismatches_before_new_extraction(self):
        self.run_replay(self.source)
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            self.run_replay(self.dest, 8, k=9)
        self.assertFalse(self.seen)
        with self.assertRaisesRegex(ValueError, "out of range"):
            self.run_replay(self.root / "range", 9)
        self.assertFalse(self.seen)
        snap = boundary(self.source, 6)
        snap.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checkpoint hash"):
            self.run_replay(self.root / "corrupt", 8)
        self.assertFalse(self.seen)
        with self.assertRaises(FileExistsError):
            self.run_replay(self.source, 8)
        (self.source / "resume.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing session checkpoints"):
            self.run_replay(self.root / "legacy", 8)
        self.assertFalse(self.seen)

    def test_changed_data_model_and_edited_rows_fail_closed(self):
        self.run_replay(self.source)
        original = self.spec
        self.spec = ModelSpec(
            role="extractor",
            provider="tencent-tokenhub",
            model="changed",
            api_key_env="OFFLINE_TEST_KEY",
        )
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            self.run_replay(self.root / "changed-model", 8)
        self.assertFalse(self.seen)
        self.spec = original
        self.prepare([unit("other", 8)])
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            self.run_replay(self.root / "changed-data", 8)
        self.assertFalse(self.seen)
        self.prepare([unit("one", 8)])
        path = self.source / "replay.jsonl"
        path.write_text(path.read_text().replace('"user": "one"', '"user": "other"', 1))
        with self.assertRaisesRegex(ValueError, "session mismatch"):
            self.run_replay(self.dest, 8)
        self.assertFalse(self.seen)

    def test_dashboard_resumes_from_last_flushed_row_with_only_the_extractor(self):
        self.failure = "network"
        with (
            self.assertLogs("octop_memory", level="WARNING"),
            self.assertRaises(ExtractionUnavailable),
        ):
            self.run_replay(self.source)
        job = dict(
            id="src",
            run="runs/source",
            dataset="personamem",
            system="octop",
            status="failed",
            k=5,
            sessions=6,
            total=dict(sessions=8),
            started=1,
            models={},
            action="replay",
        )
        dump(self.source / "progress.json", job)
        item = inspect_run(self.root, job["run"])
        self.assertTrue(item["run"]["can_resume"])
        self.assertEqual(item["run"]["sessions"], 7)
        app = Dashboard(self.root)
        data = dict(action="resume", source=job["run"], from_session=8)
        with self.assertRaises(ValueError):
            app.start({**data, "from_session": 9})
        with self.assertRaises(ValueError):
            app.start({**data, "source": "runs/../source"})
        app.models["extractor"] = dict(
            model="hy4", provider="tencent-tokenhub", api_key_env="TOKENHUB_API_KEY"
        )
        app.keys["extractor"] = "offline"
        with (
            patch("memory_evals.dashboard.jobs.subprocess.Popen") as popen,
            patch("memory_evals.dashboard.jobs.threading.Thread"),
        ):
            new = app.start(data)
        args = popen.call_args.args[0]
        self.assertEqual(args[args.index("--from-session") + 1], "8")
        self.assertEqual(args[args.index("--resume-from") + 1], str(self.source))
        self.assertIn("--replay-only", args)
        self.assertEqual(new["models"], dict(extractor="hy4"))
        self.assertNotEqual(new["run"], job["run"])
        tracker = Tracker(self.root, new)
        tracker.event("reused", dict(sessions=7, turns=7, recalled=1))
        tracker.event("restored", dict(session=7))
        self.assertEqual((new["calls"], new["sessions"], new["recalled"]), (0, 7, 1))
        self.assertIn("已恢复", new["message"])
