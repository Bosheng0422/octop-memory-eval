# 验证评分规则的输入输出、逐操作记录和统计口径。

"""Checkpoint-only scoring and resume regressions. No dataset or model required."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from memory_evals.halumem.grading import aggregate_grades, grade_session
from memory_evals.halumem.score_operations import score_run


def point(content, *, updated=False, source="system"):
    return {
        "memory_content": content,
        "memory_type": "Persona Memory",
        "memory_source": source,
        "importance": 0.75,
        "is_update": "True" if updated else "False",
        "original_memories": ["old value"] if updated else [],
    }


class OperationGradingTest(unittest.TestCase):
    def test_unretrieved_updates_route_to_integrity_and_skipped_probe_fails(self):
        session = {
            "dialogue": [],
            "memory_points": [
                point("update", updated=True),
                point("false memory", source="interference"),
            ],
        }
        with self.assertRaisesRegex(ValueError, "Missing checkpoint"):
            grade_session(None, session, [], [], {})
        result = grade_session(None, session, [], [], {0: []})
        metrics = aggregate_grades([result])
        self.assertEqual(metrics["memory_integrity"]["recall(all)"], 0)
        self.assertEqual(metrics["memory_accuracy"]["interference_accuracy(all)"], 1)
        self.assertIsNone(metrics["memory_update"]["correct_update_memory_ratio(all)"])

    def test_post_run_reuses_qa_and_cache_and_only_grades_new_atoms(self):
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            directory = Path(folder)
            manifest = {
                "config": {"judge": "unit-test"},
                "users": [
                    {
                        "index": 0,
                        "sessions": [
                            {"index": 0, "status": "complete"},
                            {"index": 1, "status": "pending"},
                        ],
                    }
                ],
            }
            (directory / "manifest.json").write_text(json.dumps(manifest))
            source = directory / "users/0/sessions/0.json"
            source.parent.mkdir(parents=True)
            snapshot = {
                "memory": {
                    "atoms": [
                        {"id": "earlier", "assertion": "prior fact"},
                        {"id": "new", "assertion": "new fact"},
                    ],
                    "atom_changes": {"created": ["new"]},
                },
                "dialogue": [{"timestamp": "then", "role": "user", "content": "test"}],
                "memory_points": [point("changed", updated=True)],
                "questions": [
                    {
                        "question": "Q",
                        "prediction": "A",
                        "grade": {"label": "Correct", "reasoning": "saved"},
                    }
                ],
                "update_contexts": {"0": ["new fact"]},
            }
            source.write_text(json.dumps(snapshot))
            with (
                patch(
                    "memory_evals.halumem.grading.grade_question",
                    side_effect=AssertionError("QA rerun"),
                ),
                patch(
                    "memory_evals.halumem.grading._grade_update",
                    return_value={"memory_update_type": "Correct"},
                ) as update,
                patch(
                    "memory_evals.halumem.grading._grade_accuracy",
                    return_value={
                        "memory_accuracy_score": 2,
                        "is_included_in_golden_memories": "true",
                    },
                ) as check_accuracy,
            ):
                result = score_run(directory, client=object())
                self.assertEqual(score_run(directory, client=object()), result)
                self.assertEqual(check_accuracy.call_count, 1)
                self.assertEqual(check_accuracy.call_args.args[-1], "new fact")
                update.assert_called_once()
            self.assertEqual(result["scored_sessions"], 1)
            self.assertEqual(result["manifest_sessions"], 2)
            self.assertEqual(
                result["overall_score"]["question_answering"]["correct_qa_ratio(all)"],
                1,
            )
            cache = json.loads(
                (directory / result["sessions"][0]["records"]).read_text()
            )
            self.assertNotIn(
                "system_response", cache["records"]["question_answering_records"][0]
            )


if __name__ == "__main__":
    unittest.main()
