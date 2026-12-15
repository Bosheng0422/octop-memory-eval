# 检查本地快照的迁移、模型来源记录和目标目录保护。
import fcntl
import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from memory_evals.halumem.prepare_tencent import prepare, tencent_config
from memory_evals.halumem.store import (
    base_session,
    metrics,
    save,
    session_path,
    summarize,
)


def read(path):
    return json.loads(path.read_bytes())


def original_files(folder):
    return {
        p.relative_to(folder): hashlib.sha256(p.read_bytes()).digest()
        for p in folder.rglob("*")
        if p.is_file()
    }


class TestPrepareTencent(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name) / "source"
        self.target = Path(temp.name) / "cloud"
        self.source.mkdir()
        (self.source / ".writer.lock").touch()
        self.cfg = {
            "provider": "ollama-local",
            "extractor": "extract",
            "reader": "read",
            "judge": "local-judge",
            "model_digests": {"extract": "abc", "read": "def"},
            "data_sha256": "hash",
            "data_revision": "d",
            "rubric_revision": "r",
            "octop_memory_version": "1.0.5",
            "schema_version": 1,
            "user_indices": [0],
            "extraction_budget": {"short_tokens": 2048},
        }
        docs = []
        self.database = self.source / "users/0/memory.sqlite"
        self.database.parent.mkdir(parents=True)
        with closing(sqlite3.connect(self.database)) as con:
            con.execute("CREATE TABLE eval_meta (key TEXT PRIMARY KEY, value TEXT)")
            for si, status in enumerate(("complete", "complete", "running", "pending")):
                source = {
                    "start_time": str(si),
                    "end_time": str(si),
                    "dialogue": [{"role": "user", "content": "Example conversation"}],
                    "memory_points": [{"is_update": "True"}],
                    "questions": []
                    if si == 1
                    else [
                        {"question": "What?", "answer": "Some fact"},
                        {"question": "And?", "answer": "Another fact"},
                    ],
                }
                doc = base_session("sample", si, source)
                doc["status"] = status
                if si < 3:
                    trace = {
                        "raw": {"events": [{"content": f"message {si}"}]},
                        "atom_changes": {"created": [f"fact {si}"]},
                    }
                    con.execute(
                        "INSERT INTO eval_meta VALUES (?,?)",
                        (
                            "halumem_eval/session/" + doc["session_id"],
                            json.dumps(trace),
                        ),
                    )
                    doc["memory"] = trace
                    doc["update_contexts"] = {"0": ["prior memory"]}
                    for qi, question in enumerate(doc["questions"]):
                        if si == 2 and qi == 1:
                            continue
                        question.update(
                            prediction=f"Original answer {qi}",
                            snippets=[{"text": "Retrieved context"}],
                            context="Actual prompt",
                            grade={"label": "Omission", "reasoning": "Local judgement"},
                            lexical={"f1": 0.5},
                        )
                    save(session_path(self.source, 0, si), doc)
                docs.append(summarize(doc))
            con.commit()
        users = [
            {
                "index": 0,
                "uuid": "sample",
                "sessions": docs,
                "session_count": 4,
                "question_count": 6,
            }
        ]
        self.manifest = self.source / "manifest.json"
        save(
            self.manifest,
            {
                "dataset": "HaluMem-Medium",
                "status": "interrupted",
                "config": self.cfg,
                "users": users,
                "metrics": metrics(users),
            },
        )
        (self.source / "operations.json").write_text('{"old_local_score": 1}')

    def test_copies_history_without_old_scores_and_repeated_prepare_is_read_only(self):
        before = original_files(self.source)
        manifest = prepare(self.source, self.target)
        self.assertEqual(before, original_files(self.source))
        self.assertEqual(manifest["config"], tencent_config(self.cfg))
        self.assertEqual(manifest["migration"]["source_config"], self.cfg)
        self.assertEqual(manifest["status"], "awaiting_credentials")
        self.assertEqual(manifest["metrics"]["answered"], 3)
        self.assertEqual(manifest["metrics"]["graded"], 0)
        self.assertFalse(any(manifest["metrics"]["grades"].values()))
        self.assertEqual(
            [r["status"] for r in manifest["users"][0]["sessions"]],
            ["awaiting_grade", "awaiting_grade", "running", "pending"],
        )
        self.assertFalse((self.target / "operations.json").exists())
        path = session_path(self.target, 0, 0)
        doc = read(path)
        old = read(session_path(self.source, 0, 0))
        self.assertEqual(doc["source_status"], "complete")
        for key in ("memory", "dialogue", "memory_points", "update_contexts"):
            self.assertEqual(doc[key], old[key])
        for i, question in enumerate(doc["questions"]):
            for key in ("prediction", "snippets", "context"):
                self.assertEqual(question[key], old["questions"][i][key])
            self.assertEqual(question["prediction_provenance"]["model_digest"], "def")
            self.assertEqual(
                question["prediction_provenance"]["provider"], "ollama-local"
            )
            self.assertIsNone(question["grade"])
            self.assertNotIn("lexical", question)
        self.assertEqual(doc["memory_provenance"]["model"], "extract")
        self.assertFalse(session_path(self.target, 0, 3).exists())
        self.assertIsNone(
            read(session_path(self.target, 0, 2))["questions"][1]["prediction"]
        )
        doc["questions"][0]["grade"] = {
            "provider": "tencent-tokenhub",
            "label": "Correct",
        }
        save(path, doc)
        prior = original_files(self.target)
        prepare(self.source, self.target)
        self.assertEqual(prior, original_files(self.target))

    def test_wal_and_ingest_committed_before_session_document_checkpoint(self):
        stale_path = session_path(self.source, 0, 2)
        stale = read(stale_path)
        stale["memory"] = None
        for q in stale["questions"]:
            q["prediction"] = None
        save(stale_path, stale)
        with closing(sqlite3.connect(self.database)) as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA wal_autocheckpoint=0")
            con.execute("CREATE TABLE just_committed (uid INTEGER)")
            con.execute("INSERT INTO just_committed VALUES (19)")
            con.commit()
            self.assertGreater(Path(str(self.database) + "-wal").stat().st_size, 0)
            before = original_files(self.source)
            prepare(self.source, self.target)
            self.assertEqual(before, original_files(self.source))
        target_db = self.target / "users/0/memory.sqlite"
        with closing(sqlite3.connect(target_db)) as con:
            self.assertEqual(
                con.execute("SELECT uid FROM just_committed").fetchall(), [(19,)]
            )
        recovered = read(session_path(self.target, 0, 2))
        self.assertIsNotNone(recovered["memory"])
        self.assertEqual(recovered["memory_provenance"]["provider"], "ollama-local")
        self.assertEqual(recovered["status"], "running")

    def test_active_writer_and_foreign_target_are_left_alone(self):
        with (self.source / ".writer.lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaisesRegex(RuntimeError, "active process"):
                prepare(self.source, self.target)
            self.assertFalse(self.target.exists())
        original = read(self.manifest)
        save(self.manifest, {**original, "status": "running"})
        with self.assertRaisesRegex(ValueError, "Stop the source"):
            prepare(self.source, self.target)
        save(self.manifest, original)
        self.target.mkdir()
        sentinel = self.target / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaisesRegex(ValueError, "Target exists"):
            prepare(self.source, self.target)
        self.assertEqual(sentinel.read_text(), "keep")

    def test_staging_failure_never_publishes_half_a_checkpoint(self):
        original = original_files(self.source)
        with patch(
            "memory_evals.halumem.prepare_tencent.save",
            side_effect=OSError("simulated write failure"),
        ):
            with self.assertRaisesRegex(OSError, "simulated"):
                prepare(self.source, self.target)
        self.assertEqual(original_files(self.source), original)
        self.assertFalse(self.target.exists())
        self.assertEqual(
            prepare(self.source, self.target)["status"], "awaiting_credentials"
        )


if __name__ == "__main__":
    unittest.main()
