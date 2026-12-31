"""Offline acceptance tests for history boundaries, preparers and diagnostic units."""

import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

from memory_evals.datasets.catalog import PROFILES
from memory_evals.datasets.common import case, question, session
from memory_evals.datasets.longmemeval import longmemeval
from memory_evals.datasets.prepare import prepare, prepared, validate
from memory_evals.evaluators.scoring import assess, score
from memory_evals.metrics.coverage import aggregate
from memory_evals.providers.factory import client
from memory_evals.runner.recall import recall_again
from memory_evals.runner.replay import replay
from memory_evals.systems.octop.adapter import OctopMemorySystem
from memory_evals.systems.octop.snapshot import query_checkpoint
from tests.fixtures import checkpoint, scripted_extraction
from tests.fixtures import session as fixture


class CatalogTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def put(self, name, value):
        path = self.root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(value))
        return path

    def test_profiles_are_distinct_and_task_sets_do_not_run(self):
        self.assertEqual(len(PROFILES), 17)
        self.assertEqual(
            Counter(p.mode for p in PROFILES.values()),
            dict(fact=1, session=1, turn=4, context=3, mcq=1, trace=1, task=6),
        )
        for key, profile in PROFILES.items():
            if profile.mode == "task":
                with self.assertRaises(ValueError):
                    replay(
                        key,
                        self.root,
                        self.root / "never",
                        Mock(),
                        limit_users=1,
                        limit_sessions=None,
                        k=5,
                    )

    def test_adapters_never_pass_gold_or_answer_ids_to_memory(self):
        item = dict(
            question_id="q",
            question_type="basic",
            question="Where?",
            answer="SECRET",
            question_date="today",
            haystack_session_ids=["answer_a", "b", "b"],
            answer_session_ids=["answer_a"],
            haystack_dates=["2023/02/03 (Fri) 10:11"] * 3,
            haystack_sessions=[[dict(content="hi", role="user", has_answer=True)]] * 3,
        )
        self.put("data/longmemeval-cleaned/longmemeval_s_cleaned.json", [item])
        (unit,) = longmemeval(self.root, 1)
        self.assertEqual([s["id"] for s in unit["sessions"]], ["s0", "s1", "s2"])
        self.assertEqual(unit["sessions"][-1]["questions"][0]["evidence"], ["s0"])
        for s in unit["sessions"]:
            text = str(s["dialogue"])
            self.assertNotIn("answer", text)
            self.assertNotIn("SECRET", text)

    def test_validate_rejects_future_reference_and_duplicate_event(self):
        a = session("a", [dict(id="e1", role="user", content="old")])
        b = session("b", [dict(id="e2", role="user", content="new")])
        a["questions"] = [question("q", "when?", refs=["e2"])]
        with self.assertRaisesRegex(ValueError, "future"):
            validate(case("u", [a, b]), "turn")
        a["questions"] = []
        b["dialogue"][0]["id"] = "e1"
        with self.assertRaisesRegex(ValueError, "Repeated"):
            validate(case("u", [a, b]), "turn")

    def test_prepare_hash_and_isolation(self):
        p = self.put(
            "data/HaluMem/HaluMem-Medium.jsonl",
            dict(uuid="u", sessions=[fixture(1, "Beacon picked red")]),
        )
        folder = self.root / "prep"
        prepare(self.root, folder, ["halumem"], 1)
        self.assertEqual(next(prepared(folder / "halumem", "halumem"))[0], "u")
        (folder / "halumem/cases.jsonl").write_text(p.read_text())
        with self.assertRaisesRegex(ValueError, "modified"):
            list(prepared(folder / "halumem", "halumem"))

    def test_v2_expands_in_order_without_executing_or_injecting_gold(self):
        d = "data/longmemeval-v2/"
        self.put(d + "haystacks/lme_v2_small.json", {"q": ["b", "a"]})
        self.put(
            d + "questions.jsonl",
            dict(
                id="q",
                question_type="test",
                image=None,
                question="Who?",
                answer="SECRET",
            ),
        )
        (self.root / d / "trajectories.jsonl").write_text(
            "".join(
                json.dumps(
                    dict(
                        id=k,
                        goal=k,
                        states=[
                            dict(
                                action=None, accessibility_tree="obs", thought="SECRET"
                            )
                        ],
                    )
                )
                + "\n"
                for k in ["a", "b"]
            )
        )
        folder = self.root / "prep"
        prepare(self.root, folder, ["longmemeval-v2"], 1)
        _, history = next(prepared(folder / "longmemeval-v2", "longmemeval-v2"))
        self.assertEqual([s["id"] for s in history], ["b", "a"])
        self.assertNotIn("SECRET", str([s["dialogue"] for s in history]))
        self.assertFalse(history[0]["questions"])

    def test_pending_and_snapshot_recall_without_extraction(self):
        data = self.put(
            "history.jsonl",
            dict(
                uuid="u",
                sessions=[
                    fixture(
                        1, "Beacon selected the label amber", [("Zircon", "later")]
                    ),
                    fixture(
                        2, "Zircon selected the label violet", [("Zircon", "violet")]
                    ),
                ],
            ),
        )
        model = Mock(model="fixture", truncation_events=[])
        model.call_llm.side_effect = lambda prompt, **kw: scripted_extraction(
            prompt, seen=[], **kw
        )
        out = self.root / "one"
        replay(
            "halumem",
            data,
            out,
            OctopMemorySystem(model),
            limit_users=1,
            limit_sessions=2,
            k=3,
            checkpoints=True,
        )
        trace = json.loads((out / "replay.jsonl").read_text().splitlines()[0])["trace"]
        self.assertEqual(trace["candidates_pending"][0]["status"], "pending")
        self.assertEqual(trace["candidates"][0]["status"], "promoted")
        second = self.root / "two"
        recall_again(out, second, 1, query_checkpoint)
        before, after = map(
            json.loads, (second / "replay.jsonl").read_text().splitlines()
        )
        self.assertNotIn("violet", before["questions"][0]["rendered"])
        self.assertIn("violet", after["questions"][0]["rendered"])
        self.assertEqual(json.loads((second / "manifest.json").read_text())["k"], 1)
        with self.assertRaises(ValueError):
            score(out, "unused", offline=True)

    def test_session_scoring_and_reference_only_denominators(self):
        s = checkpoint([], [dict(layer="raw", source_id="D1:1", text="red")], "red")
        s["questions"][0].update(evidence=["s0"], question="Which?", answer="red")
        scores = aggregate(assess([s], None, mode="session"))
        self.assertEqual(scores["recall"]["coverage"]["hits"], 1)
        s["questions"][0]["evidence"] = []
        judge = Mock()
        judge.call_llm.return_value = '{"supported":true,"quote":"red"}'
        scores = aggregate(assess([s], None, judge, mode="context"))
        self.assertEqual(scores["context"]["sufficiency"]["hits"], 1)
        self.assertIsNone(scores["recall"]["coverage"]["rate"])

    @patch.dict(
        os.environ,
        {
            "EVAL_JUDGE_BASE_URL": "https://example.invalid/v1",
            "EVAL_JUDGE_API_KEY": "fixture-only",
        },
        clear=True,
    )
    def test_providers_are_role_specific_and_do_not_send_on_setup(self):
        with self.assertRaises(ValueError):
            client("extractor", "openai-compat", "m")
        remote = client("judge", "openai-compat", "m")
        self.assertEqual(remote.model, "m")
        self.assertNotIn("fixture-only", remote.endpoint_id)
        with self.assertRaises(ValueError):
            client("extractor", "openai-compat", "m", constrain=True)
