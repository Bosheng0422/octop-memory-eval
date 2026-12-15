"""Contract checks against the installed library, with all transports offline."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from octop_memory.application import config
from octop_memory.application.runtime import MemoryRuntime
from octop_memory.ports.llm import DEFAULT_EXTRACT_MAX_TOKENS, LLMClientError
from octop_memory.service import MemoryService

from memory_evals.core.dialogue import normalize_session
from memory_evals.core.system import ExtractionUnavailable
from memory_evals.dashboard.artifacts import describe
from memory_evals.evaluators.scoring import score
from memory_evals.providers.config import ModelSpec, resolve_model_spec
from memory_evals.providers.factory import build_client
from memory_evals.providers.metering import MeteredLLMClient
from memory_evals.runner.replay import replay
from memory_evals.systems.octop.adapter import OctopMemorySystem
from memory_evals.systems.octop.defaults import recall_limit
from memory_evals.systems.octop.ingest import UserMemory, capture_event
from memory_evals.systems.octop.single import run_memory
from tests.fixtures import session
from tests.test_dashboard import prepare_fixture
from tests.test_local_model import response


def completion(reason, content):
    return dict(
        choices=[dict(finish_reason=reason, message=dict(content=content))],
        usage=dict(prompt_tokens=71, completion_tokens=24),
    )


class NativeOctopTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "runs" / "example"
        self.spec = ModelSpec(
            role="extractor",
            provider="tencent-tokenhub",
            model="hy4",
            api_key_env="OFFLINE_TEST_KEY",
        )
        with patch.dict("os.environ", OFFLINE_TEST_KEY="offline-test-only"):
            self.client = build_client(self.spec)

    def test_same_requests_as_direct_library_on_both_sides_of_old_threshold(self):
        def dummy(prompt, **opts):
            return '{"candidates":[],"episodes":[]}'

        for n in (9, 16, 17, 24):
            with self.subTest(turns=n):
                dialogue = [
                    dict(
                        id=f"e{i}",
                        role="user",
                        timestamp=f"2026-01-01T00:00:{i:02d}+00:00",
                        content=f"Preference {i}. " + ("detailed narrative " * 50),
                    )
                    for i in range(n)
                ]
                bare = Mock()
                bare.call_llm.side_effect = dummy
                with UserMemory(self.root / f"direct{n}.sqlite", bare) as user:
                    runtime = MemoryRuntime(user.memory, llm=bare)
                    runtime.capture(
                        dict(
                            session_id="s",
                            thread_id="s",
                            host="eval",
                            events=[
                                capture_event(t)
                                for t in normalize_session("s", dialogue)
                            ],
                        )
                    )
                    reference = runtime.extract({"session_id": "s"})
                wrapped = Mock(model="fixture", last_usage=None)
                wrapped.call_llm.side_effect = dummy
                with OctopMemorySystem(MeteredLLMClient(wrapped)) as system:
                    system.reset("u")
                    trace = system.add_session("s", dialogue).trace
                self.assertEqual(
                    bare.call_llm.call_args_list, wrapped.call_llm.call_args_list
                )
                self.assertEqual(trace["extraction"]["pages"], reference["pages"])
                self.assertGreaterEqual(len(trace["extraction"]["requests"]), 2)
                self.assertEqual(
                    trace["extraction"]["max_tokens"], DEFAULT_EXTRACT_MAX_TOKENS
                )

    def test_library_policy_changes_flow_through_without_an_eval_setting(self):
        dialogue = [dict(role="user", content="I collect old telescopes and maps.")]
        payloads = []

        def fake(path, payload):
            payloads.append(payload)
            return completion("stop", '{"candidates":[],"episodes":[]}')

        with (
            patch.dict(
                config.DEFAULT_EXTRACTION_CFG,
                max_tokens=3267,
                max_candidates=6,
                regen_pages=False,
                promote=False,
            ),
            patch.object(self.client._inner, "_request", side_effect=fake),
        ):
            with OctopMemorySystem(self.client) as system:
                system.reset("u")
                result = system.add_session("s", dialogue).trace["extraction"]
                self.assertEqual(
                    system.manifest_info()["extraction_budget"]["max_tokens"], 3267
                )
                self.assertIsNone(result["pages"])
            run_memory(dialogue, "Any collections?", self.client)
        self.assertEqual([p["max_tokens"] for p in payloads], [3267] * 4)
        self.assertIn("at most 6 candidates", payloads[0]["messages"][0]["content"])
        self.assertTrue(all("thinking" not in p for p in payloads))

    def test_truncation_keeps_raw_and_question_and_does_not_invent_a_retry(self):
        prepare_fixture(self.root)
        with (
            patch.object(
                self.client._inner,
                "_request",
                return_value=completion("length", '{"candidates":['),
            ) as mock,
            self.assertLogs("octop_memory", level="WARNING"),
        ):
            replay(
                "locomo",
                self.root / "datasets/prepared/locomo",
                self.output,
                OctopMemorySystem(self.client),
                limit_users=1,
                limit_sessions=None,
                checkpoints=True,
                models={"extractor": self.spec},
            )
        self.assertEqual(mock.call_count, 1)
        self.assertEqual(
            mock.call_args.args[1]["max_tokens"], DEFAULT_EXTRACT_MAX_TOKENS
        )
        meta = json.loads((self.output / "manifest.json").read_text())
        row = json.loads((self.output / "replay.jsonl").read_text())
        self.assertEqual(row["trace"]["raw"]["count"], 1)
        self.assertEqual(row["trace"]["extraction"]["failure_reason"], "length")
        self.assertEqual(
            row["trace"]["extraction"]["requests"][0]["finish_reason"], "length"
        )
        self.assertEqual(len(row["questions"]), 1)
        self.assertTrue((self.output / "checkpoints/0.sqlite").is_file())
        self.assertEqual(meta["overrides"], {})
        self.assertEqual(meta["k"], recall_limit())
        self.assertEqual(meta["extractor_usage"]["completion_tokens"], 24)
        self.assertEqual(meta["extractor_usage"]["errors"], 1)
        self.assertEqual(meta["extraction"]["failure_rate"], 1.0)
        self.assertEqual(meta["extraction"]["truncation_rate"], 1.0)
        self.assertEqual(
            score(self.output, "unused", offline=True)["extraction"], meta["extraction"]
        )
        self.assertEqual(
            describe(self.root, "runs/example")["extraction"], meta["extraction"]
        )

    def test_recovered_parse_and_nonfatal_episode_count_separately(self):
        prepare_fixture(self.root)
        replies = [
            completion("stop", "not JSON"),
            completion("stop", '{"candidates":[]}'),
            completion("length", "partial"),
        ]
        with patch.object(self.client._inner, "_request", side_effect=replies) as mock:
            replay(
                "locomo",
                self.root / "datasets/prepared/locomo",
                self.output,
                OctopMemorySystem(self.client),
                limit_users=1,
                limit_sessions=None,
                k=8,
            )
        self.assertEqual(mock.call_count, 3)
        meta = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(meta["overrides"], {"k": 8})
        q = meta["extraction"]
        self.assertEqual(
            (q["attempted"], q["failed"], q["episode_failures"]), (1, 0, 1)
        )
        self.assertEqual((q["parse_errors"], q["truncated"]), (1, 1))

    def test_auth_failure_interrupts_without_a_scoreable_manifest_or_raw_error(self):
        prepare_fixture(self.root)
        with (
            patch.object(
                self.client._inner,
                "_request",
                side_effect=LLMClientError("HTTP 401 private-fixture"),
            ),
            self.assertLogs("octop_memory", level="WARNING"),
            self.assertRaises(ExtractionUnavailable),
        ):
            replay(
                "locomo",
                self.root / "datasets/prepared/locomo",
                self.output,
                OctopMemorySystem(self.client),
                limit_users=1,
                limit_sessions=None,
            )
        self.assertFalse((self.output / "manifest.json").exists())
        log = (self.output / "extraction.json").read_text()
        self.assertNotIn("private-fixture", log)
        self.assertNotIn("offline-test-only", log)
        self.assertEqual(json.loads(log)["reason"], "HTTP 401")

    def test_native_recall_omits_limit_unless_explicit(self):
        with OctopMemorySystem(self.client) as system:
            system.reset("u")
            with patch.object(
                MemoryService, "recall", return_value=Mock(snippets=[], rendered="")
            ) as recall:
                system.search("question")
                self.assertNotIn("limit", recall.call_args.kwargs)
                system.search("question", k=9)
                self.assertEqual(recall.call_args.kwargs["limit"], 9)

    def test_ollama_uses_only_library_options_even_on_length(self):
        spec = resolve_model_spec(
            "extractor",
            overrides=dict(
                provider="ollama", model="qwen3:4b", temperature=1, max_tokens=7000
            ),
        )
        client = build_client(spec)
        self.assertIsNone(spec.max_tokens)
        self.assertIsNone(spec.temperature)
        with (
            patch(
                "memory_evals.providers.ollama.urlopen",
                return_value=response("length", "partial"),
            ) as http,
            self.assertLogs("octop_memory", level="WARNING"),
        ):
            with OctopMemorySystem(client) as system:
                system.reset("u")
                trace = system.add_session(
                    "s", session(1, "This is my first preference.")["dialogue"]
                ).trace
        self.assertEqual(http.call_count, 1)
        self.assertEqual(trace["extraction"]["failure_reason"], "length")
        payload = json.loads(http.call_args.args[0].data)
        self.assertEqual(
            payload["options"],
            dict(temperature=0, num_predict=DEFAULT_EXTRACT_MAX_TOKENS),
        )
        self.assertNotIn("think", payload)

    def test_openai_transport_follows_native_request_and_parse_contract(self):
        from inspect import signature
        from io import BytesIO

        from octop_memory.ports.llm import OpenAICompatClient

        base = "http://127.0.0.1:10999/v1"
        spec = resolve_model_spec(
            "extractor",
            overrides=dict(
                provider="openai-compat",
                base_url=base,
                model="light-1",
                model_heavy="heavy-2",
                api_key_env="OFFLINE_TEST_KEY",
                max_tokens=50000,
                temperature=0.8,
            ),
        )
        model = build_client(spec)
        native = OpenAICompatClient(
            base_url=base,
            model="light-1",
            model_heavy="heavy-2",
            api_key="offline-fixture",
        )
        self.assertEqual(
            spec.timeout_seconds,
            signature(OpenAICompatClient).parameters["timeout_seconds"].default,
        )
        invocations = []

        def reply(req, timeout):
            invocations.append((json.loads(req.data), timeout))
            return BytesIO(json.dumps(completion("length", "partial")).encode())

        with patch("urllib.request.urlopen", side_effect=reply):
            for kwargs in [
                dict(tier="heavy", temperature=0.2),
                dict(
                    temperature=0.0,
                    max_tokens=DEFAULT_EXTRACT_MAX_TOKENS,
                    response_format="json",
                ),
            ]:
                self.assertEqual(
                    native.call_llm("sample", **kwargs),
                    model.call_llm("sample", **kwargs),
                )
                self.assertEqual(invocations[-1], invocations[-2])
        self.assertNotIn("max_tokens", invocations[0][0])
        self.assertEqual(model.last_finish_reason, "length")

    def test_skipped_capture_is_not_a_success_or_failure(self):
        from collections import Counter

        from memory_evals.metrics.extraction import outcome, summarize

        with patch.object(
            self.client._inner,
            "_request",
            side_effect=AssertionError("no events to send"),
        ) as http:
            with OctopMemorySystem(self.client) as system:
                system.reset("u")
                result = system.add_session("empty", []).trace["extraction"]
        http.assert_not_called()
        q = summarize(Counter(outcome(result)))
        self.assertEqual(q["skipped"], 1)
        self.assertEqual(q["attempted"], 0)
        self.assertIsNone(q["failure_rate"])
        self.assertIsNone(q["promotion_rate"])
