"""Exercise checkout commands in fresh interpreters without model calls."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memory_evals import cli
from memory_evals.core.dialogue import normalize_session
from memory_evals.core.paths import ROOT
from memory_evals.halumem.store import DEFAULT_DATA


class EntryPointsTest(unittest.TestCase):
    def cli(self, module, *args):
        # -S excludes site-packages, including octop-memory. The offline path
        # must remain usable when the backend and model transports are absent.
        return subprocess.run(
            [sys.executable, "-E", "-B", "-S", "-m", module, *args],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    def test_source_commands_default_to_local_dataset_root(self):
        for command in ("check", "prepare"):
            with (
                self.subTest(command=command),
                patch.object(sys, "argv", ["memory-evals", command, "--out", "out"]),
                patch.object(cli, command) as action,
                patch.object(cli, "inventory"),
            ):
                cli.main()
                self.assertEqual(action.call_args.args[0], ROOT / "datasets/raw")

    def test_offline_pipeline_and_legacy_cli_without_octop(self):
        listing = self.cli("memory_evals", "list")
        self.assertEqual(self.cli("pure_memory", "list"), listing)
        self.assertIn("locomo | turn", listing)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "user/LoCoMo/data/locomo10.json"
            raw.parent.mkdir(parents=True)
            conversation = {
                "session_1": [{"dia_id": "m1", "speaker": "A", "text": "Tea"}],
                "session_1_date_time": "1:00 pm on 1 May, 2023",
            }
            qa = [
                {
                    "question": "Drink?",
                    "category": 1,
                    "answer": "Tea",
                    "evidence": ["m1"],
                }
            ]
            raw.write_text(
                json.dumps([dict(sample_id="u", conversation=conversation, qa=qa)])
            )
            data = root / "prepared"
            self.cli("memory_evals", "prepare", "locomo", "--root", root, "--out", data)
            run = root / "full"
            self.cli(
                "pure_memory",
                "run",
                "locomo",
                "--data",
                data / "locomo",
                "--system",
                "full-context",
                "--offline-score",
                "--out",
                run,
            )
            summary = json.loads((run / "summary.json").read_text())
            self.assertEqual(summary["recall"]["hit_at_k"]["rate"], 1)
            self.cli("memory_evals", "score", "--out", run, "--offline-score")
            self.assertEqual(json.loads((run / "summary.json").read_text()), summary)
            self.cli("pure_memory", "report", run, "--out", root / "report.html")
            self.assertIn("locomo", (root / "report.html").read_text())

    def test_legacy_scripts_launch_from_outside_the_checkout(self):
        self.assertEqual(ROOT, Path(__file__).resolve().parents[1])
        self.assertEqual(DEFAULT_DATA, ROOT / ".cache/HaluMem-Medium.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            for name in (
                "run_medium",
                "run_halumem",
                "show_corpus",
                "prepare_tencent",
                "serve_report",
                "summarize_medium",
                "score_operations",
            ):
                with self.subTest(script=name):
                    process = subprocess.run(
                        [sys.executable, "-B", ROOT / f"{name}.py", "--help"],
                        cwd=tmp,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    self.assertIn("--help", process.stdout)

    def test_session_normalization_is_label_free_and_ordered(self):
        turn = dict(
            role="user",
            content="A",
            timestamp="Jan 01, 2025, 12:00:00",
            answer="SECRET",
        )
        self.assertEqual(
            normalize_session("s", [turn]),
            [
                dict(
                    id="s-m00",
                    role="user",
                    content="A",
                    timestamp_iso="2025-01-01T12:00:00+00:00",
                )
            ],
        )
        self.assertNotIn("id", turn)
        with self.assertRaisesRegex(ValueError, "chronological"):
            normalize_session("s", [turn, dict(turn, timestamp="2025-01-01T11:00:00Z")])
        with self.assertRaisesRegex(ValueError, "another session"):
            normalize_session("s", [dict(turn, session_id="other")])
