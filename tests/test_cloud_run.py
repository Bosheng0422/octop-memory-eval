# 覆盖腾讯云批量入口、模型角色选择、配置和续跑路径。

"""Exercise the migration and cloud resume together using only scripted model replies."""

import io
import json
import os
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from memory_evals.halumem import run_medium
from memory_evals.halumem.prepare_tencent import prepare
from memory_evals.halumem.store import base_session, save, session_path, summarize
from memory_evals.systems.octop.ingest import UserMemory
from tests.fixtures import read, scripted_extraction, session


def write_local_checkpoint(folder, users, config):
    history = users[0]["sessions"][0]
    doc = base_session(users[0]["uuid"], 0, history)
    db = folder / "users/0/memory.sqlite"
    db.parent.mkdir(parents=True)
    extractor = Mock(truncation_events=[])
    extractor.call_llm.side_effect = lambda prompt, **kw: scripted_extraction(
        prompt, seen=[], **kw
    )
    with UserMemory(db, extractor) as memory:
        doc["memory"] = memory.ingest(doc["session_id"], history["dialogue"])
        for q, prediction in zip(doc["questions"], ["amber", "violet"], strict=True):
            q.update(memory.recall(q["question"], f"local-{q['index']}"))
            q.update(prediction=prediction, grade={"label": "Correct"})
    doc["status"] = "complete"
    save(session_path(folder, 0, 0), doc)
    manifest = run_medium.new_manifest(users, [0], config)
    manifest["users"][0]["sessions"][0] = summarize(doc)
    manifest["status"] = "interrupted"
    (folder / ".writer.lock").touch()
    run_medium.publish(manifest, folder)
    return doc


class CloudResumeTest(unittest.TestCase):
    def test_grade_saved_answers_then_resume_new_sessions_in_cloud(self):
        users = [
            {
                "uuid": "ada",
                "sessions": [
                    session(
                        1,
                        "Beacon selected the label amber",
                        [("Beacon", "amber"), ("Beacon label", "amber")],
                    ),
                    session(
                        2, "Harbor selected the label ochre", [("Harbor", "ochre")]
                    ),
                ],
            }
        ]
        templates = {
            "PROMPT_MEMZERO": "READ {question}\n{context}",
            "EVALUATION_PROMPT_FOR_QUESTION": "{reference_answer}\n{response}",
        }
        worker = Mock(truncation_events=[])
        judge = Mock()

        def grade(prompt, **_):
            reference, response = prompt.splitlines()
            label = "Correct" if response == reference else "Hallucination"
            return json.dumps({"evaluation_result": label, "reasoning": "fixture"})

        judge.call_llm.side_effect = grade
        blocked = AssertionError("The cloud run touched a local or external service")
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch.dict(os.environ, {"TOKENHUB_API_KEY": "offline-fixture"}),
            patch("socket.socket.connect", side_effect=blocked),
            patch.object(run_medium, "urlopen", side_effect=blocked),
            patch.object(run_medium, "OllamaClient", side_effect=blocked),
            patch.object(run_medium, "load_users", return_value=users),
            patch(
                "memory_evals.evaluators.halumem._read_template",
                side_effect=lambda _, __, n: templates[n],
            ),
            patch(
                "memory_evals.providers.tencent.TencentTokenHubClient",
                side_effect=lambda model, **kw: (
                    judge if kw.get("json_schema") else worker
                ),
            ),
        ):
            source, target = Path(tmp) / "local", Path(tmp) / "cloud"
            args = Namespace(
                data=Path(tmp) / "unused.jsonl",
                model="hy4-flash",
                provider="tencent-tokenhub",
                prompt_key=False,
                run_dir=target,
                all_users=False,
                user_index=0,
                grade_existing_only=True,
            )
            shared = run_medium.config_for(args, [0])
            local_config = {
                k: v for k, v in shared.items() if not k.endswith("_provider")
            }
            local_config.update(
                provider="ollama-local",
                reader="local-reader",
                extractor="local-extractor",
                judge="local-judge",
            )
            old = write_local_checkpoint(source, users, local_config)
            self.assertTrue(
                all(q["snippets"] and q["context"] for q in old["questions"])
            )
            original = session_path(source, 0, 0).read_bytes()
            migrated = prepare(source, target, model=args.model)
            self.assertEqual(migrated["metrics"]["grades"]["Correct"], 0)

            with patch.object(run_medium, "UserMemory", side_effect=blocked):
                worker.call_llm.side_effect = blocked
                run_medium.run(args)
                first = read(target / "manifest.json")
                self.assertEqual(first["status"], "graded_existing")
                totals = first["metrics"]
                self.assertEqual(
                    (totals["completed_sessions"], totals["session_count"]), (1, 2)
                )
                self.assertEqual((totals["answered"], totals["question_count"]), (2, 3))
                self.assertEqual(
                    totals["grades"], {"Correct": 1, "Hallucination": 1, "Omission": 0}
                )
                self.assertFalse(session_path(target, 0, 1).exists())
                saved = read(session_path(target, 0, 0))
                self.assertEqual(saved["memory"], old["memory"])
                self.assertEqual(saved["memory_provenance"]["model"], "local-extractor")
                for q, previous in zip(
                    saved["questions"], old["questions"], strict=True
                ):
                    for field in ("prediction", "context", "snippets", "evidence"):
                        self.assertEqual(q[field], previous[field])
                    self.assertEqual(
                        q["prediction_provenance"],
                        {"model": "local-reader", "provider": "ollama-local"},
                    )
                    self.assertEqual(q["grade"]["provider"], args.provider)
                    self.assertEqual(q["grade"]["model"], args.model)
                run_medium.run(args)
                self.assertEqual(judge.call_llm.call_count, 2)
                worker.call_llm.assert_not_called()
                self.assertEqual(read(session_path(target, 0, 0)), saved)

            new_sessions, reader_prompts = [], []

            def respond(prompt, **kw):
                if prompt.startswith("READ "):
                    reader_prompts.append(prompt)
                    return "ochre"
                return scripted_extraction(prompt, seen=new_sessions, **kw)

            worker.call_llm.side_effect = respond
            args.grade_existing_only = False
            run_medium.run(args)
            done = read(target / "manifest.json")
            self.assertEqual(done["status"], "complete")
            self.assertEqual(done["metrics"]["completed_sessions"], 2)
            self.assertEqual(
                done["metrics"]["grades"],
                {"Correct": 2, "Hallucination": 1, "Omission": 0},
            )
            self.assertEqual(judge.call_llm.call_count, 3)
            self.assertEqual(new_sessions, ["ada/s1"])
            self.assertEqual(len(reader_prompts), 1)
            self.assertIn("Harbor selected the label ochre", reader_prompts[0])
            fresh = read(session_path(target, 0, 1))
            cloud = {"provider": args.provider, "model": args.model}
            self.assertEqual(fresh["memory_provenance"], cloud)
            self.assertEqual(fresh["questions"][0]["prediction_provenance"], cloud)
            self.assertEqual(read(session_path(target, 0, 0)), saved)
            self.assertEqual(session_path(source, 0, 0).read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
