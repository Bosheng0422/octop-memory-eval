# 用小语料和替身客户端验证会话顺序、提炼快照、召回和续跑。

"""Exercise the full replay/resume entry point without a model or downloaded corpus."""

import io
import json
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import run_medium
from medium_store import session_path
from session_memory import UserMemory


def session(day, fact, questions=()):
    stamp = f"Sep {day:02}, 2025, 18:00:00"
    source = {
        "start_time": stamp,
        "end_time": stamp,
        "dialogue": [{"role": "user", "timestamp": stamp, "content": fact}],
        "memory_points": [],
    }
    if questions:
        source["questions"] = [
            {
                "question": q,
                "answer": a,
                "question_type": "Fact Recall",
                "evidence": [{"memory_content": a}],
            }
            for q, a in questions
        ]
    return source


def scripted_extraction(prompt, *, seen, **_):
    marker = "INPUT (raw events to extract from):"
    if marker not in prompt:
        return '{"episodes":[]}'
    events, _ = json.JSONDecoder().raw_decode(prompt.rsplit(marker, 1)[1].lstrip())
    (event,) = events
    if (
        "session_id" not in event
    ):  # Episode extractor serializes a different input shape.
        return '{"episodes":[]}'
    subject, *_, label = event["content"].split()
    seen.append(event["session_id"])
    return json.dumps(
        {
            "candidates": [
                {
                    "candidate_type": "Decision",
                    "title": f"{subject} label",
                    "assertion": event["content"],
                    "verbatim_quote": event["content"],
                    "quote_event_id": event["event_id"],
                    "subject": {"name": subject, "entity_type": "Project"},
                    "source_refs": [event["event_id"]],
                    "confidence": "high",
                    "importance": "high",
                    "recommended_action": "promote",
                    "promotion_reason": f"Chosen label {label}",
                }
            ]
        }
    )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class MediumReplayTest(unittest.TestCase):
    def test_interrupted_replay_resumes_at_the_right_history_boundary(self):
        users = [
            {
                "uuid": "ada",
                "sessions": [
                    session(
                        1, "Beacon selected the label amber", [("Beacon", "amber")]
                    ),
                    session(
                        2, "Zircon selected the label violet"
                    ),  # missing questions, retained history
                    session(
                        3,
                        "Harbor selected the label ochre",
                        [("Zircon", "violet"), ("Beacon", "amber")],
                    ),
                ],
            },
            {
                "uuid": "ben",
                "sessions": [
                    session(
                        1, "Beacon selected the label cobalt", [("Beacon", "cobalt")]
                    ),
                ],
            },
        ]
        extraction_sessions = []
        extractor, reader, judge = Mock(truncation_events=[]), Mock(), Mock()
        extractor.call_llm.side_effect = lambda p, **kw: scripted_extraction(
            p, seen=extraction_sessions, **kw
        )
        reader_inputs = []

        def answer(prompt, **_):
            topic, context = prompt.split("\n", 1)
            reader_inputs.append((topic, context))
            for word in ("amber", "violet", "cobalt"):
                if f"{topic} selected the label {word}" in context:
                    return word
            return "unknown"

        reader.call_llm.side_effect = answer
        grades = []

        def grade(prompt, **_):
            reference, prediction = prompt.splitlines()
            grades.append((reference, prediction))
            if len(grades) == 3:
                raise RuntimeError("simulated judge interruption")
            label = "Correct" if prediction == reference else "Omission"
            return json.dumps({"evaluation_result": label, "reasoning": "fixture"})

        judge.call_llm.side_effect = grade
        templates = {
            "PROMPT_MEMZERO": "{question}\n{context}",
            "EVALUATION_PROMPT_FOR_QUESTION": "{reference_answer}\n{response}",
        }
        providers = {"extractor": extractor, "reader": reader, "judge": judge}

        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.object(run_medium, "load_users", return_value=users),
            patch.object(
                run_medium,
                "config_for",
                return_value={name: name for name in providers},
            ),
            patch.object(
                run_medium,
                "OllamaClient",
                side_effect=lambda name, **_: providers[name],
            ),
            patch(
                "grading._read_template",
                side_effect=lambda _, __, name: templates[name],
            ),
            patch(
                "socket.socket.connect",
                side_effect=AssertionError("Unexpected network call"),
            ),
        ):
            folder = Path(tmp)
            args = Namespace(
                data=folder / "unused.jsonl",
                run_dir=folder,
                all_users=True,
                user_index=0,
                extractor="extractor",
                reader="reader",
                judge="judge",
            )
            with self.assertRaisesRegex(RuntimeError, "simulated judge interruption"):
                run_medium.run(args)
            interrupted = read(folder / "manifest.json")
            self.assertEqual(interrupted["status"], "interrupted")
            self.assertEqual(interrupted["metrics"]["completed_sessions"], 2)
            self.assertEqual(interrupted["metrics"]["answered"], 3)
            self.assertEqual(interrupted["metrics"]["grades"]["Correct"], 2)
            empty = read(session_path(folder, 0, 1))
            self.assertEqual(empty["questions"], [])
            self.assertEqual(empty["memory"]["raw"]["count"], 1)
            partial = read(session_path(folder, 0, 2))
            self.assertEqual(partial["questions"][1]["prediction"], "amber")
            self.assertIsNone(partial["questions"][1]["grade"])
            self.assertFalse(session_path(folder, 1, 0).exists())

            run_medium.run(args)
            done = read(folder / "manifest.json")
            self.assertEqual(done["status"], "complete")
            for metric in (
                "session_count",
                "completed_sessions",
                "question_count",
                "answered",
            ):
                self.assertEqual(done["metrics"][metric], 4)
            self.assertEqual(
                done["metrics"]["grades"],
                {"Correct": 4, "Omission": 0, "Hallucination": 0},
            )
            self.assertEqual(
                extraction_sessions, ["ada/s0", "ada/s1", "ada/s2", "ben/s0"]
            )
            self.assertEqual(
                len(reader_inputs), 4
            )  # The stored prediction was graded without a second read.
            self.assertEqual(
                Counter(grades),
                {
                    ("amber", "amber"): 3,
                    ("violet", "violet"): 1,
                    ("cobalt", "cobalt"): 1,
                },
            )
            ada = read(session_path(folder, 0, 2))
            self.assertEqual(
                ada["questions"][0]["snippets"][0]["raw_event_ids"], ["ada/s1-m00"]
            )
            self.assertEqual(partial["memory"], ada["memory"])
            ben = read(session_path(folder, 1, 0))
            self.assertIn("cobalt", ben["questions"][0]["context"])
            self.assertNotIn("amber", ben["questions"][0]["context"])
            with UserMemory(folder / "users/0/memory.sqlite", extractor) as db:
                self.assertEqual(len(db.atoms()), 3)
                with self.assertRaisesRegex(ValueError, "history cutoff"):
                    db.recall("Beacon", "late", expected_session_id="ada/s0")
            with UserMemory(folder / "users/1/memory.sqlite", extractor) as db:
                self.assertEqual(
                    [a["raw_event_ids"] for a in db.atoms()], [["ben/s0-m00"]]
                )

            calls = (
                extractor.call_llm.call_count,
                reader.call_llm.call_count,
                judge.call_llm.call_count,
            )
            run_medium.run(args)
            self.assertEqual(
                calls,
                (
                    extractor.call_llm.call_count,
                    reader.call_llm.call_count,
                    judge.call_llm.call_count,
                ),
            )


if __name__ == "__main__":
    unittest.main()
