"""Version observability never calls models or rewrites the source evaluation."""

import json
import tempfile
import unittest
from pathlib import Path

from memory_evals.core.files import digest, dump
from memory_evals.dashboard import benchmarks
from memory_evals.dashboard.jobs import Dashboard
from tests.test_dashboard import request


def fixture(
    root, name, version, answers, *, k=5, model="fixture", source="shared", **options
):
    path = root / "runs" / name
    path.mkdir(parents=True)
    dump(
        path / "manifest.json",
        dict(
            dataset="personamem",
            mode="context",
            sha256=source,
            system=dict(
                name="octop", native_defaults={"recall_limit": 5}, recall_mode="recall"
            ),
            octop_memory=version,
            extractor=model,
            backend="sqlite",
            sessions=1,
            k=k,
            k_source="octop-memory",
            workload=dict(units=1, queries=len(answers), sessions=1, turns=1),
            models={
                "extractor": dict(
                    model=model, provider="ollama", api_key_env="DO_NOT_COPY"
                )
            },
            extraction=dict(
                attempted=1,
                succeeded=1,
                truncated=0,
                candidates=4,
                promoted=3,
                conflicts=1,
            ),
            **options,
        ),
    )
    questions = [
        dict(id=f"q{i}", question=f"样本问题 {i}", answer="A", evidence=[], snippets=[])
        for i in range(len(answers))
    ]
    row = dict(
        user="sample",
        trace=dict(
            session_id="s0",
            raw=dict(events=[], count=1),
            input_sha256="input",
            candidates=[],
            atoms=[],
            episodes=[],
            decisions=[],
            active_atom_count=3,
        ),
        questions=questions,
    )
    (path / "replay.jsonl").write_text(json.dumps(row) + "\n")
    scored = [
        dict(id=f"q{i}", sufficiency=dict(supported=val, reason="离线示例"))
        for i, val in enumerate(answers)
    ]
    (path / "scores.jsonl").write_text(
        json.dumps(dict(user="sample", session="s0", questions=scored)) + "\n"
    )
    dump(
        path / "summary.json",
        dict(
            queries=len(answers),
            judge="judge",
            judge_provider="ollama",
            context=dict(
                sufficiency=dict(
                    hits=answers.count(True),
                    total=len(answers) - answers.count(None),
                    invalid=answers.count(None),
                )
            ),
        ),
    )
    return "runs/" + name


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = Dashboard(self.root)
        self.a = fixture(self.root, "first", "1.0.7", [True, True, False, None])
        self.b = fixture(self.root, "second", "1.0.8", [False, True, True, None])

    def test_catalog_and_paired_transitions(self):
        code, data = request(self.app, "/api/benchmarks")
        self.assertEqual(code, 200)
        self.assertNotIn(b"DO_NOT_COPY", data)
        self.assertEqual(len(json.loads(data)["records"]), 2)
        code, data = request(self.app, f"/api/comparison?target={self.b}&base={self.a}")
        self.assertEqual(code, 200)
        result = json.loads(data)
        self.assertEqual(result["reasons"], [])
        self.assertEqual(result["target"]["score"], 2 / 3)
        self.assertEqual(result["base"]["stats"]["conflict"], 0.25)
        self.assertEqual(result["counts"], dict(loss=1, gain=1, same=1, excluded=1))
        self.assertEqual(result["changes"][0]["before"]["j"], 0)
        self.assertEqual(result["changes"][1]["after"]["j"], 2)

    def test_incompatible_or_derived_run_has_no_delta(self):
        for i, kwargs in enumerate(
            (
                dict(k=9),
                dict(source="changed"),
                dict(model="other"),
                dict(resumed_from={"from_session": 2}),
                dict(recalled_from="source"),
            )
        ):
            other = fixture(
                self.root, f"different{i}", "1.0.8", [True, True, True, None], **kwargs
            )
            result = benchmarks.compare(self.app, other, self.a)
            self.assertTrue(result["reasons"])
            self.assertFalse(result["changes"])
            self.assertFalse(result["counts"])

    def test_incomplete_or_unknown_version_never_becomes_baseline(self):
        unknown = fixture(self.root, "missing", None, [False])
        source = self.root / self.a
        (source / "summary.json").unlink()
        for r in benchmarks.catalog(self.app)["records"]:
            if r["id"] in (self.a, unknown):
                self.assertFalse(r["eligible"])
                self.assertEqual(request(self.app, "/api/baseline", r)[0], 400)
        (source / "manifest.json").unlink()
        dump(
            source / "progress.json",
            dict(
                run=self.a,
                dataset="personamem",
                status="failed",
                system="octop",
                k=5,
                version="1.0.7",
                started=123,
                sessions=1,
                total={"sessions": 2},
                models={"extractor": "fixture"},
            ),
        )
        partial = benchmarks.compare(self.app, self.a)["target"]
        self.assertEqual(partial["version"], "1.0.7")
        self.assertIsNone(partial["score"])

    def test_mismatched_query_or_validity_disables_comparison(self):
        diff = fixture(self.root, "invalid", "1.0.8", [True, None, True, False])
        self.assertIn(
            "有效判分题目集合不同",
            benchmarks.compare(self.app, diff, self.a)["reasons"],
        )
        path = self.root / self.b / "replay.jsonl"
        row = json.loads(path.read_text())
        row["questions"][0]["answer"] = "changed"
        path.write_text(json.dumps(row) + "\n")
        self.assertIn(
            "一一对应", benchmarks.compare(self.app, self.b, self.a)["reasons"][0]
        )

    def test_baseline_is_persistent_auditable_and_reversible(self):
        def catalog():
            return benchmarks.catalog(Dashboard(self.root))

        item = next(r for r in catalog()["records"] if r["id"] == self.a)
        files = {p: digest(p) for p in (self.root / self.a).iterdir()}
        self.assertEqual(
            request(self.app, "/api/baseline", item, origin="https://example.org")[0],
            403,
        )
        self.assertEqual(request(self.app, "/api/baseline", item)[0], 200)
        self.assertEqual(
            [r["id"] for r in catalog()["records"] if r["pinned"]], [self.a]
        )
        self.assertEqual(files, {p: digest(p) for p in files})
        path = self.root / self.a / "manifest.json"
        dump(path, {**json.loads(path.read_text()), "k": 3})
        self.assertEqual(catalog()["stale"], [item["group"]])
        self.assertEqual(request(self.app, "/api/baseline", item)[0], 400)
        self.assertEqual(
            request(self.app, "/api/baseline", dict(group=item["group"], id=None))[0],
            200,
        )
        self.assertEqual(catalog()["stale"], [])
        self.assertEqual(
            request(self.app, "/api/comparison?target=runs/../../private")[0], 400
        )

    def test_invalid_summary_cannot_be_pinned_or_create_a_delta(self):
        path = self.root / self.a / "summary.json"
        summary = json.loads(path.read_text())
        summary["context"]["sufficiency"]["hits"] = 3
        dump(path, summary)
        item = next(
            r for r in benchmarks.catalog(self.app)["records"] if r["id"] == self.a
        )
        self.assertEqual(request(self.app, "/api/baseline", item)[0], 400)
        result = benchmarks.compare(self.app, self.b, self.a)
        self.assertIn("逐题记录与汇总分数不一致", result["reasons"])
        self.assertFalse(result["base"]["eligible"])
        self.assertFalse(result["counts"])

    def test_native_policy_can_change_but_session_input_must_match(self):
        path = self.root / self.b / "manifest.json"
        meta = json.loads(path.read_text())
        meta["system"]["native_defaults"]["extraction_budget"] = 42
        dump(path, meta)
        paired = benchmarks.compare(self.app, self.b, self.a)
        self.assertTrue(paired["policy_changed"])
        self.assertFalse(paired["reasons"])
        path = self.root / self.b / "replay.jsonl"
        row = json.loads(path.read_text())
        row["trace"]["input_sha256"] = "different"
        path.write_text(json.dumps(row) + "\n")
        self.assertIn(
            "实际会话和输入不同",
            benchmarks.compare(self.app, self.b, self.a)["reasons"],
        )

    def test_trace_uses_only_extraction_attempts(self):
        for run in (self.a, self.b):
            path = self.root / run
            (path / "summary.json").unlink()
            (path / "scores.jsonl").unlink()
            meta = json.loads((path / "manifest.json").read_text())
            meta["dataset"] = "state-bench"
            meta["extraction"]["succeeded"] = int(run == self.b)
            dump(path / "manifest.json", meta)
        result = benchmarks.compare(self.app, self.b, self.a)
        self.assertFalse(result["reasons"])
        self.assertEqual(result["base"]["score"], 0)
        self.assertEqual(result["target"]["score"], 1)
        self.assertEqual(result["target"]["metric"], "success")
        self.assertFalse(result["changes"])

    def test_same_size_different_units_are_not_comparable(self):
        folder = self.root / self.b
        for name in ("replay.jsonl", "scores.jsonl"):
            path = folder / name
            row = json.loads(path.read_text())
            path.write_text(json.dumps(dict(row, user="different")) + "\n")
        by_id = {r["id"]: r for r in benchmarks.catalog(self.app)["records"]}
        self.assertEqual(by_id[self.a]["unit_ids"], ["sample"])
        self.assertEqual(by_id[self.b]["unit_ids"], ["different"])
        self.assertNotEqual(by_id[self.a]["protocol"], by_id[self.b]["protocol"])
        self.assertFalse(by_id[self.b]["can_repeat"])
        result = benchmarks.compare(self.app, self.a, self.b)
        self.assertIn("单元 ID 或顺序不同", result["reasons"])
        self.assertFalse(result["changes"])
        manifest = folder / "manifest.json"
        dump(manifest, dict(json.loads(manifest.read_text()), unit_ids=["sample"]))
        result = benchmarks.compare(self.app, self.a, self.b)
        self.assertIn("实际回放单元 ID 与运行清单不一致", result["reasons"])

    def test_qa_uses_answer_grades_and_separate_group(self):
        p = self.root / "reports/qa"
        p.mkdir(parents=True)
        dump(
            p / "manifest.json",
            dict(
                dataset="HaluMem-Medium",
                status="complete",
                config=dict(
                    octop_memory_version="1.0.6",
                    extractor="fixture",
                    data_sha256="shared",
                ),
                metrics=dict(
                    question_count=4,
                    completed_sessions=1,
                    grades=dict(Correct=1, Omission=2, Hallucination=1),
                ),
                users=[],
            ),
        )
        row = next(r for r in benchmarks.catalog(self.app)["records"] if r["qa"])
        self.assertEqual(row["group"], "halumem/qa")
        self.assertEqual(row["score"], 0.25)
        self.assertEqual(row["metric"], "accuracy")
        with self.assertRaisesRegex(ValueError, "同一数据集"):
            benchmarks.compare(self.app, self.a, "reports/qa")
        self.assertEqual(request(self.app, "/api/baseline", row)[0], 400)

        def write_report(folder, version, labels):
            path = folder / "users/0/sessions"
            path.mkdir(parents=True)
            manifest = json.loads((p / "manifest.json").read_text())
            manifest["config"]["octop_memory_version"] = version
            manifest["users"] = [dict(index=0, sessions=[dict(index=0)])]
            manifest["metrics"]["grades"] = {
                label: labels.count(label) for label in labels
            }
            dump(folder / "manifest.json", manifest)
            dump(
                path / "0.json",
                dict(
                    session_id="0/0",
                    questions=[
                        dict(
                            index=i,
                            question=str(i),
                            answer="yes",
                            grade=dict(label=label),
                        )
                        for i, label in enumerate(labels)
                    ],
                ),
            )

        write_report(p, "1.0.6", ["Correct", "Omission", "Omission", "Hallucination"])
        write_report(
            p.parent / "new",
            "1.0.8",
            ["Correct", "Hallucination", "Correct", "Omission"],
        )
        result = benchmarks.compare(self.app, "reports/new", "reports/qa")
        self.assertFalse(result["reasons"])
        self.assertEqual(result["counts"], {"gain": 1, "same": 3})
        self.assertEqual(len(result["changes"]), 3)
        self.assertEqual(result["target"]["score"], 0.5)
