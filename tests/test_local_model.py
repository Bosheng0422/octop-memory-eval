# 用替身验证 Ollama 请求、结构化回复重试及拆批。

"""Model-free tests of bounded retries against octop-memory's installed prompt protocols."""

import io
import json
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from octop_memory.pipeline.episode import EpisodeExtractor
from octop_memory.pipeline.episode.prompts import render_episode_prompt
from octop_memory.pipeline.extractor import CandidateExtractor
from octop_memory.pipeline.extractor.prompts import render_prompt, render_retry_prompt
from octop_memory.ports.llm import LLMClientError
from octop_memory.types import RawEvent

from memory_evals.providers.config import ModelSpec
from memory_evals.providers.factory import build_client
from memory_evals.providers.ollama import OllamaClient


def event(index):
    return RawEvent(
        id=f"r{index}",
        host="fixture",
        session_id="history",
        thread_id="history",
        user="u",
        timestamp=datetime(2025, 5, 1, tzinfo=UTC) + timedelta(seconds=index),
        event_type="assistant_message" if index % 2 else "user_message",
        content=f"Trace {index} records a complete exchange about the Orion project.",
    )


def inputs(prompt):
    return json.loads(
        prompt.split("\nINPUT (raw events to extract from):\n")[1].removesuffix(
            "\n\nOUTPUT:\n"
        )
    )


def response(reason, content):
    return io.BytesIO(
        json.dumps(
            {"done_reason": reason, "done": True, "message": {"content": content}}
        ).encode()
    )


def item(key, row):
    source = {
        "verbatim_quote": row["content"],
        "quote_event_id": row["event_id"],
        "source_refs": [row["event_id"]],
    }
    if key == "episodes":
        return {**source, "summary": row["content"], "emotion": "neutral"}
    return {
        **source,
        "candidate_type": "Fact",
        "title": "fixture",
        "assertion": row["content"],
        "subject": {"name": "Orion", "entity_type": "Project"},
        "confidence": "high",
        "importance": "high",
        "recommended_action": "promote",
        "promotion_reason": "explicit",
    }


class EvidenceConstraintTest(unittest.TestCase):
    def test_only_candidate_calls_use_the_current_batch_ids_when_enabled(self):
        ids = ["t001", "t002"]
        events = json.dumps(
            [
                dict(
                    event_id=k,
                    event_type="user_message",
                    content="tea",
                    timestamp="2025-01-01",
                )
                for k in ids
            ]
        )
        prompt = render_prompt(events)
        retry = render_retry_prompt(prompt, "{}")
        for enabled in (False, True):
            spec = ModelSpec(role="extractor", constrain_ids=enabled)
            client = build_client(spec, metered=False)
            for query in (prompt, retry, render_episode_prompt(events), "Other query"):
                with (
                    self.subTest(constrained=enabled, query=query[:20]),
                    patch(
                        "memory_evals.providers.ollama.urlopen",
                        return_value=response("stop", "{}"),
                    ) as http,
                ):
                    client.call_llm(query, response_format="json")
                    body = json.loads(http.call_args.args[0].data)
                    self.assertEqual(body["messages"][-1]["content"], query)
                    schema = body["format"]
                    if query not in (prompt, retry) or (
                        not enabled and query == prompt
                    ):
                        self.assertEqual(schema, "json")
                        continue
                    fields = schema["properties"]["candidates"]["items"]["properties"]
                    ref = {"type": "string"}
                    if enabled:
                        ref["enum"] = ids
                        self.assertEqual(fields["source_refs"]["minItems"], 1)
                    self.assertEqual(fields["source_refs"]["items"], ref)
                    self.assertEqual(fields["quote_event_id"], ref)


class SplitExtractionTest(unittest.TestCase):
    def test_malformed_candidate_retry_uses_product_schema(self):
        client = OllamaClient("fixture", recover_extraction=True)
        row = {
            "event_id": "s0-m0",
            "event_type": "user_message",
            "content": "Orion",
            "timestamp": "2025-01-01",
        }
        prompt = render_prompt(json.dumps([row]))
        retry = render_retry_prompt(prompt, '{"answer":"invalid"}')
        with patch(
            "memory_evals.providers.ollama.urlopen",
            side_effect=[
                response("stop", '{"answer":"invalid"}'),
                response("stop", json.dumps({"candidates": [item("candidates", row)]})),
            ],
        ) as http:
            client.call_llm(prompt, response_format="json")
            result = client.call_llm(retry, response_format="json")
        bodies = [json.loads(c.args[0].data) for c in http.call_args_list]
        self.assertEqual(bodies[0]["format"], "json")
        schema = bodies[1]["format"]
        self.assertEqual(schema["required"], ["candidates"])
        required = schema["properties"]["candidates"]["items"]["required"]
        self.assertEqual(set(required), set(json.loads(result)["candidates"][0]))

    def test_recurses_at_exchange_boundaries_and_preserves_all_events(self):
        for key, render, extractor in [
            ("candidates", render_prompt, CandidateExtractor),
            ("episodes", render_episode_prompt, EpisodeExtractor),
        ]:
            for newest_first in (False, True):
                with self.subTest(key=key, newest_first=newest_first):
                    rows = [event(i) for i in range(6)]
                    if newest_first:
                        rows.reverse()
                    leaves = []
                    client = OllamaClient("fixture", recover_extraction=True)

                    def serve(req, timeout):
                        body = json.loads(req.data)
                        prompt = body["messages"][-1]["content"]
                        batch = inputs(prompt)
                        self.assertEqual(
                            prompt,
                            render(json.dumps(batch, ensure_ascii=False, indent=2)),
                        )
                        self.assertEqual(body["options"]["num_predict"], 2048)
                        if len(batch) > 2:
                            return response(
                                "length",
                                '{"candidates":[{"part":"discard this fragment"}',
                            )
                        leaves.append(batch)
                        objects = [
                            item(key, msg)
                            for msg in batch
                            if msg["event_type"] == "user_message"
                        ]
                        # Let the real product parser reject a complete but invalid item.
                        objects.append({"unexpected_field": True})
                        return response("stop", json.dumps({key: objects}))

                    with patch(
                        "memory_evals.providers.ollama.urlopen", side_effect=serve
                    ):
                        result = extractor(llm=client).extract(
                            rows, session_id="history"
                        )
                    self.assertIsNone(result.failure_reason)
                    self.assertEqual(
                        [msg["event_id"] for leaf in leaves for msg in leaf],
                        [r.id for r in rows],
                    )
                    self.assertEqual([len(leaf) for leaf in leaves], [2, 2, 2])
                    self.assertEqual(
                        [obj.quote_event_id for obj in getattr(result, key)],
                        [r.id for r in rows if r.event_type == "user_message"],
                    )
                    self.assertEqual(len(result.warnings), 3)
                    self.assertEqual(client.calls, 5)
                    self.assertEqual(
                        [r["retry_sizes"] for r in client.truncation_events],
                        [[2, 4], [2, 2]],
                    )
                    self.assertTrue(
                        all(
                            r["outcome"] == "complete" and r["key"] == key
                            for r in client.truncation_events
                        )
                    )

    def test_unsplittable_partial_response_does_not_become_a_success(self):
        data = [
            {
                "event_id": "r",
                "event_type": "user_message",
                "content": "fixture",
                "timestamp": "2025-01-01",
            }
        ]
        prompt = render_prompt(json.dumps(data))
        with patch(
            "memory_evals.providers.ollama.urlopen",
            side_effect=lambda *a, **kw: response("length", '{"candidates":[{}'),
        ) as http:
            for text, fmt, enabled in [
                (prompt, "text", True),
                (prompt, "json", False),
                ("arbitrary judge " + prompt, "json", True),
                (render_retry_prompt(prompt, "invalid"), "json", True),
                (prompt, "json", True),
            ]:
                client = OllamaClient("fixture", recover_extraction=enabled)
                with self.assertRaisesRegex(LLMClientError, "generation token limit"):
                    client.call_llm(text, response_format=fmt)
                self.assertEqual(client.calls, 1)
            self.assertEqual(http.call_count, 5)
            self.assertEqual(client.truncation_events[0]["outcome"], "unsplittable")

    def test_one_failed_half_fails_the_batch_and_depth_is_bounded(self):
        rows = [
            {
                "event_id": f"r{i}",
                "event_type": "user_message",
                "content": "fixture",
                "timestamp": "2025-01-01",
            }
            for i in range(4)
        ]
        prompt = render_prompt(json.dumps(rows))
        for final in (
            '{"candidates":[{}',
            '{"episodes":[]}',
            '{"candidates":[null]}',
            '{"candidates":[{"source_refs":["r0"]}]}',
        ):
            with (
                self.subTest(final=final),
                patch(
                    "memory_evals.providers.ollama.urlopen",
                    side_effect=[
                        response("length", ""),
                        response("stop", '{"candidates":[{"first":"complete"}]}'),
                        response("stop", final),
                    ],
                ),
            ):
                client = OllamaClient("fixture", recover_extraction=True)
                with self.assertRaises(LLMClientError):
                    client.call_llm(prompt, response_format="json")
                self.assertEqual(client.truncation_events[0]["outcome"], "failed")
        with (
            patch("memory_evals.providers.ollama._MAX_SPLIT_DEPTH", 1),
            patch(
                "memory_evals.providers.ollama.urlopen",
                side_effect=lambda *a, **kw: response("length", ""),
            ),
        ):
            client = OllamaClient("fixture", recover_extraction=True)
            with self.assertRaisesRegex(LLMClientError, "split depth"):
                client.call_llm(prompt, response_format="json")
            self.assertEqual(
                [r["outcome"] for r in client.truncation_events],
                ["failed", "depth_limit"],
            )


if __name__ == "__main__":
    unittest.main()
