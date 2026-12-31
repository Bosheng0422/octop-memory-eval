"""V1: the reader sees choices, the auxiliary judge sees the reference."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from memory_evals.core.files import digest, dump
from memory_evals.dashboard import artifacts, benchmarks
from memory_evals.dashboard.jobs import Dashboard
from memory_evals.datasets.prepare import prepare_one
from memory_evals.evaluators.personamem import PersonaMemReader, parse_choice
from memory_evals.evaluators.scoring import score
from memory_evals.providers.config import ModelSpec
from memory_evals.reporting.html import compare
from memory_evals.runner.replay import replay
from memory_evals.systems.registry import create_system


class Model:
    def __init__(self, *answers):
        self.model = "reader"
        self.answers = iter(answers)
        self.prompts = []

    def call_llm(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return next(self.answers)


class PersonaMemTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "runs/test"
        self.raw = self.root / "datasets/raw/data/PersonaMem-v1"
        self.raw.mkdir(parents=True)
        self.prepared = self.root / "datasets/prepared"
        self.prepared.mkdir()
        self.options = ["(a) one", "(b) duplicate", "(c) duplicate", "(d) four"]
        history = [
            dict(
                role="system",
                content="Current user persona: Name: Robin\nRobin is a 32-year-old software engineer who loves SECRET.",
            ),
            dict(role="user", content="Visible history"),
            dict(role="user", content="FUTURE history"),
        ]
        dump_path = self.raw / "shared_contexts_32k.jsonl"
        dump_path.write_text(json.dumps({"shared": history}) + "\n")
        with (self.raw / "questions_32k.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "question_id",
                    "user_question_or_message",
                    "question_type",
                    "persona_id",
                    "shared_context_id",
                    "end_index_in_shared_context",
                    "all_options",
                    "correct_answer",
                ]
            )
            for i in range(3):
                writer.writerow(
                    [
                        f"q{i}",
                        "What was my choice?",
                        "facts" if i < 2 else "updates",
                        "user1",
                        "shared",
                        2,
                        repr(self.options),
                        "(c)",
                    ]
                )
        prepare_one(self.root / "datasets/raw", "personamem", self.prepared, None)

    def replay(self, system="full-context", limit=3):
        replay(
            "personamem",
            self.prepared / "personamem",
            self.out,
            create_system(system),
            limit_users=limit,
            limit_sessions=None,
        )
        return list(
            map(json.loads, (self.out / "replay.jsonl").read_text().splitlines())
        )

    def test_answer_parsing(self):
        for response in [
            "c",
            "Answer: (C)",
            "(a) and (b) fail. <final_answer> (c)</final_answer>",
            "(c) or (c)",
            "(c)<final_answer> see above",
        ]:
            self.assertEqual(parse_choice(response), "(c)")
        for response in ["", "abcd", "(a) or (c)", "none"]:
            self.assertIsNone(parse_choice(response))

    def test_primary_and_diagnostics_disagree(self):
        rows = self.replay()
        self.assertEqual(rows[0]["questions"][0]["correct_answer"], "(c)")
        self.assertNotIn("Robin", str(rows[0]["trace"]))
        reader = Model("(a) is wrong. <final_answer> (c)", "(b)", "(a) or (c)")
        judge = Model(
            '{"supported":false,"reason":"software not stated","quote":""}',
            '{"supported":true,"quote":"Visible history","reason":"ok"}',
            "broken",
        )
        summary = score(self.out, "judge", reader_client=reader, judge_client=judge)
        self.assertEqual(summary["primary_metric"], "mcq_accuracy")
        self.assertEqual(
            summary["mcq_accuracy"],
            dict(hits=1, total=3, rate=0.33333, unparsed=1, with_profile=3),
        )
        self.assertEqual(summary["mcq_by_kind"]["facts"]["rate"], 0.5)
        self.assertEqual(summary["context"]["sufficiency"]["rate"], 0.5)
        self.assertEqual(summary["context"]["sufficiency"]["invalid"], 1)
        for prompt in reader.prompts:
            self.assertIn("Visible history", prompt)
            self.assertIn("Robin", prompt)
            self.assertIn("software engineer", prompt)
            self.assertIn(repr(self.options), prompt)
            self.assertNotIn("correct_answer", prompt)
            self.assertNotIn("reference", prompt)
            self.assertNotIn("FUTURE", prompt)
            self.assertNotIn("SECRET", prompt)
        self.assertNotIn("(d) four", judge.prompts[0])
        detail = artifacts.inspect_run(self.root, "runs/test")
        self.assertEqual(
            [q["status"] for q in detail["questions"]],
            ["Correct", "Incorrect", "unparsed"],
        )
        self.assertEqual(benchmarks._primary(detail["run"]), ("mcq_accuracy", 1, 3, 0))
        compare([self.out], self.root / "report.html")
        self.assertIn("1/3", (self.root / "report.html").read_text())

    def test_empty_memory_still_answers_and_no_judge_required(self):
        self.replay("no-memory", 1)
        reader = Model("(c)")
        judge = Mock()
        summary = score(
            self.out, "unused", reader_client=reader, judge_client=judge, mcq_only=True
        )
        self.assertNotIn("Visible history", reader.prompts[0])
        self.assertEqual(summary["mcq_accuracy"]["rate"], 1)
        self.assertEqual(summary["context"]["sufficiency"]["total"], 0)
        judge.call_llm.assert_not_called()

    def test_truncation_is_wrong_but_transport_failure_is_not_a_prediction(self):
        from octop_memory.ports.llm import LLMClientError

        self.replay(limit=1)
        reader = Mock(spec=["call_llm", "last_finish_reason", "model"], model="custom")
        reader.call_llm.side_effect = LLMClientError("limit")
        reader.last_finish_reason = "length"
        result = score(self.out, "unused", reader_client=reader, mcq_only=True)
        self.assertEqual(result["mcq_accuracy"]["unparsed"], 1)
        self.assertEqual(result["mcq_accuracy"]["rate"], 0)
        reader.last_finish_reason = None
        with self.assertRaises(LLMClientError):
            score(self.out, "unused", reader_client=reader, mcq_only=True)

    def test_ambiguous_legacy_label_stops_before_reader_calls(self):
        rows = self.replay()
        del rows[-1]["questions"][0]["correct_answer"]
        (self.out / "replay.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
        reader = Model()
        with self.assertRaisesRegex(ValueError, "questions_32k.csv"):
            score(
                self.out,
                "unused",
                reader_client=reader,
                mcq_only=True,
                personamem_raw=self.root,
            )
        self.assertFalse(reader.prompts)

    def test_judge_outage_does_not_change_answer(self):
        self.replay(limit=1)
        judge = Mock(spec=["call_llm"])
        judge.call_llm.side_effect = TimeoutError("sensitive detail")
        summary = score(
            self.out, "judge", reader_client=Model("(c)"), judge_client=judge
        )
        self.assertEqual(summary["mcq_accuracy"]["rate"], 1)
        self.assertEqual(summary["context"]["sufficiency"]["invalid"], 1)
        self.assertNotIn("sensitive detail", (self.out / "scores.jsonl").read_text())

    def test_legacy_label_and_rescore_without_rejudging(self):
        rows = self.replay(limit=1)
        q = rows[0]["questions"][0]
        del q["correct_answer"], q["basic_profile"]
        with self.assertRaisesRegex(ValueError, "questions_32k.csv"):
            PersonaMemReader(None, self.root).metadata(q)
        label, profile = PersonaMemReader(None, self.raw).metadata(q)
        self.assertEqual(label, "(c)")
        self.assertEqual(profile["age"], "32")
        (self.out / "replay.jsonl").write_text(json.dumps(rows[0]) + "\n")
        old = dict(supported=False, quote="", reason="old verdict")
        (self.out / "scores.jsonl").write_text(
            json.dumps(
                dict(
                    user="q0",
                    session="batch0",
                    questions=[dict(id="q0", sufficiency=old)],
                )
            )
            + "\n"
        )
        dump(
            self.out / "summary.json",
            dict(
                judge="old",
                queries=1,
                context=dict(sufficiency=dict(hits=0, total=1, rate=0)),
            ),
        )
        hashes = {p: digest(p) for p in self.out.iterdir() if p.is_file()}
        app = Dashboard(self.root)
        with (
            patch("memory_evals.dashboard.jobs.subprocess.Popen") as launch,
            patch("memory_evals.dashboard.jobs.threading.Thread.start"),
        ):
            job = app.start(dict(action="score", source="runs/test"))
            self.assertNotEqual(job["run"], "runs/test")
            self.assertEqual(set(job["models"]), {"reader"})
            self.assertIn("--source", launch.call_args.args[0])
        new = self.root / job["run"]
        judge = Mock()
        result = score(
            new,
            "unused",
            reader_client=Model("(c)"),
            judge_client=judge,
            source=self.out,
            personamem_raw=self.raw,
        )
        judge.call_llm.assert_not_called()
        self.assertEqual(result["judge"], "old")
        self.assertTrue(result["reused_sufficiency"])
        self.assertEqual(result["context"]["sufficiency"]["hits"], 0)
        self.assertEqual(result["mcq_accuracy"]["hits"], 1)
        self.assertEqual(artifacts.describe(self.root, "runs/test")["mode"], "context")
        for p, sha in hashes.items():
            self.assertEqual(digest(p), sha)
        with self.assertRaises(FileExistsError):
            score(new, "unused", source=self.out)

    def test_version_comparison_uses_reader_and_options(self):
        self.replay(limit=1)
        meta = json.loads((self.out / "manifest.json").read_bytes())
        meta.update(
            system=dict(name="octop", recall_mode="recall"),
            octop_memory="test",
            extractor="fixed",
        )
        dump(self.out / "manifest.json", meta)
        app = Dashboard(self.root)
        for i, model in enumerate(["same", "same", "different"]):
            score(
                self.root / f"runs/qa{i}",
                "unused",
                source=self.out,
                reader_client=Model("(c)" if i else "(a)"),
                reader_spec=ModelSpec("reader", model=model),
                mcq_only=True,
            )
        result = benchmarks.compare(app, "runs/qa1", "runs/qa0")
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["counts"]["gain"], 1)
        self.assertEqual(result["target"]["group"], "personamem/mcq")
        self.assertIn(
            "回答模型不同", benchmarks.compare(app, "runs/qa2", "runs/qa1")["reasons"]
        )

    def test_dashboard_reader_is_scoped_to_v1_and_configurable(self):
        app = Dashboard(self.root)
        app.save({**app.config(), "reader": dict(provider="ollama", model="custom")})
        with (
            patch("memory_evals.dashboard.jobs.subprocess.Popen"),
            patch("memory_evals.dashboard.jobs.threading.Thread.start"),
        ):
            for action, only, roles in [
                ("run", False, {"reader", "judge"}),
                ("run", True, {"reader"}),
                ("replay", False, set()),
            ]:
                app = Dashboard(self.root)
                job = app.start(
                    dict(
                        action=action,
                        system="no-memory",
                        dataset="personamem",
                        limit=1,
                        mcq_only=only,
                    )
                )
                self.assertEqual(set(job["models"]), roles)
                if "reader" in roles:
                    self.assertEqual(job["models"]["reader"], "custom")
