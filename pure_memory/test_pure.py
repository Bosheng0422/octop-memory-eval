"""Offline regression tests. No external model, user memory or dataset required."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from test_run_medium import scripted_extraction, session

from datasets.dialogue import locomo
from evaluators.judge import support
from evaluators.scoring import assess, visible
from metrics.coverage import aggregate, summarize
from runner.replay import replay


def checkpoint(atoms, snippets, rendered):
    return dict(
        user="test",
        excluded={},
        points=[],
        trace=dict(
            session_id="s0",
            raw=dict(ids=["D1:1", "D1:2"], count=2, submitted=2),
            candidates=[dict(raw_event_ids=["D1:1"])],
            atoms=atoms,
            active_atom_count=sum(not a["deprecated"] for a in atoms),
            decisions=[],
            extraction={"warnings": []},
        ),
        questions=[
            dict(
                id="q1",
                kind=1,
                latency_ms=0,
                evidence=["D1:1", "D1:2"],
                rendered=rendered,
                snippets=snippets,
            )
        ],
    )


class EvaluationTest(TestCase):
    def test_real_ingest_and_recall_do_not_use_future_sessions_or_gold(self):
        seen = []
        model = Mock(model="fixture", truncation_events=[])

        def extract(prompt, **kw):
            self.assertNotIn("SECRET", prompt)
            return scripted_extraction(prompt, seen=seen, **kw)

        model.call_llm.side_effect = extract
        with TemporaryDirectory() as d:
            path = Path(d) / "test.jsonl"
            out = Path(d) / "run"
            person = dict(
                uuid="user1",
                sessions=[
                    session(
                        1, "Beacon selected the label amber", [("Zircon", "SECRET")]
                    ),
                    session(
                        2, "Zircon selected the label violet", [("Zircon", "SECRET")]
                    ),
                ],
            )
            path.write_text(json.dumps(person) + "\n")
            replay("halumem", path, out, model, limit_users=1, limit_sessions=2, k=5)
            first, second = map(
                json.loads, (out / "replay.jsonl").read_text().splitlines()
            )
            self.assertEqual(first["trace"]["active_atom_count"], 1)
            self.assertNotIn("violet", first["questions"][0]["rendered"])
            self.assertIn("violet", second["questions"][0]["rendered"])
            self.assertEqual(second["trace"]["active_atom_count"], 2)
            with self.assertRaises(FileExistsError):
                replay(
                    "halumem", path, out, model, limit_users=1, limit_sessions=2, k=5
                )

    def test_locomo_prefix_rejects_partial_future_and_bad_references(self):
        c = {}
        for i in (1, 2):
            c[f"session_{i}"] = [dict(dia_id=f"D{i}:1", speaker="A", text="hi")]
            c[f"session_{i}_date_time"] = f"1:00 pm on {i} May, 2023"
        questions = [
            dict(question="query", category=k, evidence=e, answer="SECRET")
            for k, e in [
                (1, ["D1:1", "D1:1"]),
                (2, ["D1:1", "D2:1"]),
                (3, ["bad"]),
                (5, []),
            ]
        ]
        (row,) = locomo(dict(conversation=c, qa=questions), 1)
        self.assertEqual(row["questions"][0]["evidence"], ["D1:1"])
        self.assertNotIn("SECRET", str(row["dialogue"]))
        self.assertEqual(
            row["excluded"],
            dict(adversarial=1, outside_prefix=1, missing_or_invalid_evidence=1),
        )

    def test_trace_distinguishes_missing_atom_raw_hit_and_render_loss(self):
        snippets = [
            dict(layer="raw", source_id="D1:1", text="complete fact"),
            dict(layer="page", source_id="D1:2", text="x"),
        ]
        row = checkpoint(
            [], snippets, "complete\n[/memory] (recalled by FTS query: complete fact)"
        )
        result = aggregate(assess([row], None))
        self.assertEqual(result["storage"]["candidate_coverage"]["hits"], 1)
        self.assertEqual(result["storage"]["atom_coverage"]["hits"], 0)
        self.assertEqual(result["recall"]["coverage"]["rate"], 0.5)
        self.assertEqual(result["recall"]["unknown_sources"], 1)
        self.assertEqual(result["context"]["coverage"]["hits"], 0)
        self.assertEqual(visible(row["questions"][0]["rendered"]), "complete")

    def test_deprecation_and_duplicate_hits(self):
        a = dict(id="a", raw_event_ids=["D1:1"], deprecated=False)
        s = dict(layer="atom", source_id="a", text="first")
        first = checkpoint([a], [s, s], "first")
        second = checkpoint([{**a, "deprecated": True}], [], "")
        before, after = assess([first, second], None)
        self.assertEqual(aggregate([before])["recall"]["coverage"]["hits"], 1)
        self.assertEqual(aggregate([after])["storage"]["atom_coverage"]["hits"], 0)
        self.assertEqual(aggregate([after])["context"]["coverage"]["total"], 2)

    def test_ungraded_is_not_a_miss_or_a_hit(self):
        self.assertIsNone(summarize([{"score": None}])["rate"])
        self.assertEqual(summarize([{"score": 1}])["partial"], 1)
        client = Mock()
        client.call_llm.return_value = '{"supported":true,"quote":"fabricated"}'
        self.assertIsNone(support(client, "real", "question", "ref")["supported"])

    def test_halumem_grades_candidate_atom_and_context_separately(self):
        row = checkpoint([], [], "")
        row["points"] = [
            dict(memory_content="fact", memory_source=s)
            for s in ("system", "interference")
        ]
        row["trace"]["candidates"][0]["assertion"] = "fact"
        judge = Mock()
        judge.rate.side_effect = lambda texts, fact: {
            "score": 2 if fact in texts else 0
        }
        result = aggregate(assess([row], judge))
        self.assertEqual(result["storage"]["candidate_coverage"]["rate"], 1)
        self.assertEqual(result["storage"]["atom_coverage"]["rate"], 0)
        self.assertEqual(result["excluded"]["interference_points"], 1)
