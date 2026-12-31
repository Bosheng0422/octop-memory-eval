"""Offline unit tests for MemorySystem adapters, baselines, and replay integration."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from memory_evals.evaluators.scoring import score
from memory_evals.providers.config import ModelSpec
from memory_evals.providers.metering import MeteredLLMClient
from memory_evals.runner.replay import replay
from memory_evals.systems.baselines import FullContextSystem, NoMemorySystem
from memory_evals.systems.octop.adapter import OctopMemorySystem
from memory_evals.systems.registry import create_system, list_systems
from tests.fixtures import scripted_extraction, session


class SystemAdapterTests(unittest.TestCase):
    def test_registry_and_planned_competitors(self) -> None:
        self.assertEqual(list_systems(), ("octop", "no-memory", "full-context"))
        with self.assertRaisesRegex(ValueError, "no live adapter"):
            create_system("memos")
        with self.assertRaisesRegex(ValueError, "no live adapter"):
            create_system("tencentdb")
        with self.assertRaises(ValueError):
            create_system("octop")

    def test_no_memory_and_full_context_baselines(self) -> None:
        nomem = create_system("no-memory")
        self.assertIsInstance(nomem, NoMemorySystem)
        with nomem:
            nomem.reset("u1")
            ingest = nomem.add_session(
                "s0", [{"id": "e0", "role": "user", "content": "I like green tea"}]
            )
            self.assertEqual(ingest.trace["raw"]["count"], 1)
            res = nomem.search("tea", k=3)
            self.assertEqual(res.snippets, [])
            self.assertEqual(res.rendered, "")

        full = create_system("full-context", max_chars=45)
        self.assertIsInstance(full, FullContextSystem)
        with full:
            full.reset("u1")
            full.add_session(
                "s0", [{"id": "e0", "role": "user", "content": "old message 12345"}]
            )
            full.add_session(
                "s1", [{"id": "e1", "role": "user", "content": "latest tea preference"}]
            )
            res = full.search("tea", k=1)
            self.assertIn("latest tea preference", res.rendered)
            self.assertNotIn("old message", res.rendered)
            self.assertTrue(all(h.text in res.rendered for h in res.snippets))

    def test_octop_system_recall_search_checkpoint_and_isolation(self) -> None:
        seen: list = []
        raw_client = Mock(model="fixture-model", truncation_events=[])
        raw_client.last_usage = {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }
        raw_client.call_llm.side_effect = lambda prompt, **kw: scripted_extraction(
            prompt, seen=seen, **kw
        )
        metered = MeteredLLMClient(
            raw_client,
            spec=ModelSpec(
                role="extractor",
                provider="ollama",
                model="fixture-model",
                input_price_per_1m=1.0,
                output_price_per_1m=2.0,
            ),
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sys_recall = OctopMemorySystem(metered, work_dir=tmp_path / "work")
            with sys_recall:
                sys_recall.reset("u1")
                sys_recall.add_session(
                    "s0",
                    [
                        {
                            "id": "s0-m00",
                            "role": "user",
                            "content": "Beacon selected amber",
                        }
                    ],
                )
                ckpt = tmp_path / "ckpt.sqlite"
                digest = sys_recall.checkpoint(ckpt)
                self.assertIsNotNone(digest)
                self.assertTrue(ckpt.is_file())
                hit = sys_recall.search("Beacon", k=5, thread_id="probe-1")
                self.assertIn("amber", hit.rendered)

                # Reset isolates the next unit completely.
                sys_recall.reset("u2")
                empty = sys_recall.search("Beacon", k=5, thread_id="probe-2")
                self.assertNotIn("amber", empty.rendered)

            sys_search = OctopMemorySystem(
                metered, work_dir=tmp_path / "search", recall_mode="search"
            )
            with sys_search:
                sys_search.reset("u3")
                sys_search.add_session(
                    "s0",
                    [
                        {
                            "id": "s0-m00",
                            "role": "user",
                            "content": "Beacon selected amber",
                        }
                    ],
                )
                search_res = sys_search.search("Beacon", k=5, thread_id="probe-3")
                self.assertIn("amber", search_res.rendered)
                self.assertTrue(
                    all(h.text in search_res.rendered for h in search_res.snippets)
                )
                self.assertEqual(sys_search.manifest_info()["recall_mode"], "search")
                self.assertGreater(sys_search.usage_summary()["calls"], 0)

    def test_replay_and_offline_score_across_systems(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "halumem.jsonl"
            person = {
                "uuid": "u1",
                "sessions": [
                    session(
                        1,
                        "Beacon selected the label amber",
                        [("Beacon", "amber")],
                    )
                ],
            }
            data.write_text(json.dumps(person) + "\n", encoding="utf-8")

            # Locomo raw fixture for offline scoring across baselines.
            locomo_path = root / "locomo.json"
            locomo_data = [
                {
                    "sample_id": "conv0",
                    "conversation": {
                        "session_1": [
                            {"dia_id": "D1:1", "speaker": "Alice", "text": "Likes tea"}
                        ],
                        "session_1_date_time": "1:00 pm on 1 May, 2023",
                    },
                    "qa": [
                        {
                            "question": "What does Alice like?",
                            "answer": "tea",
                            "category": 1,
                            "evidence": ["D1:1"],
                        }
                    ],
                }
            ]
            locomo_path.write_text(json.dumps(locomo_data), encoding="utf-8")

            nomem_out = root / "out-nomem"
            replay(
                "locomo",
                locomo_path,
                nomem_out,
                create_system("no-memory"),
                limit_users=1,
                limit_sessions=1,
                k=5,
                models={"reader": ModelSpec(role="reader", model="r-m")},
            )
            nomem_manifest = json.loads((nomem_out / "manifest.json").read_text())
            self.assertEqual(nomem_manifest["system"]["name"], "no-memory")
            self.assertEqual(nomem_manifest["models"]["reader"]["model"], "r-m")
            nomem_summary = score(nomem_out, "unused", offline=True)
            self.assertEqual(nomem_summary["recall"]["hit_at_k"]["hits"], 0)

            full_out = root / "out-full"
            replay(
                "locomo",
                locomo_path,
                full_out,
                create_system("full-context"),
                limit_users=1,
                limit_sessions=1,
                k=5,
            )
            full_summary = score(full_out, "unused", offline=True)
            self.assertEqual(full_summary["recall"]["hit_at_k"]["hits"], 1)

            # Octop system with metered client records extractor_usage in manifest.
            raw_client = Mock(model="fixture-ext", truncation_events=[])
            raw_client.last_usage = {
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 30,
            }
            raw_client.call_llm.side_effect = lambda prompt, **kw: scripted_extraction(
                prompt, seen=[], **kw
            )
            ext_spec = ModelSpec(role="extractor", model="fixture-ext")
            octop_sys = create_system(
                "octop", extractor=MeteredLLMClient(raw_client, spec=ext_spec)
            )
            octop_out = root / "out-octop"
            replay(
                "halumem",
                data,
                octop_out,
                octop_sys,
                limit_users=1,
                limit_sessions=1,
                k=5,
                models={"extractor": ext_spec},
            )
            octop_manifest = json.loads((octop_out / "manifest.json").read_text())
            self.assertEqual(octop_manifest["system"]["name"], "octop")
            self.assertEqual(octop_manifest["extractor_usage"]["calls"], 3)
            self.assertEqual(octop_manifest["extractor_usage"]["prompt_tokens"], 60)
            self.assertEqual(
                octop_manifest["models"]["extractor"]["model"], "fixture-ext"
            )
