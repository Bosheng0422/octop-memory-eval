"""Offline unit tests for role-based model configuration, transport, and metering."""

from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from octop_memory.ports.llm import LLMClientError

from memory_evals.providers.config import (
    ModelSpec,
    load_model_config,
    resolve_model_spec,
)
from memory_evals.providers.factory import build_client, client
from memory_evals.providers.metering import (
    MeteredLLMClient,
    UsageAccumulator,
)
from memory_evals.providers.ollama import OllamaClient
from memory_evals.providers.openai_compat import MeteredOpenAICompatClient
from memory_evals.providers.tencent import TencentTokenHubClient


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_: object) -> None:
        return None


class ModelConfigTests(unittest.TestCase):
    def test_precedence_cli_over_file_over_env_over_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "models.toml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "[extractor]",
                        'provider = "openai-compat"',
                        'base_url = "https://file.example/v1"',
                        'model = "file-model"',
                        'model_heavy = "file-heavy"',
                        "input_price_per_1m = 0.25",
                        "output_price_per_1m = 1.00",
                    ]
                ),
                encoding="utf-8",
            )
            file_cfg = load_model_config(cfg_path)
            with patch.dict(
                os.environ,
                {
                    "EVAL_EXTRACTOR_MODEL": "env-model",
                    "EVAL_EXTRACTOR_BASE_URL": "https://env.example/v1",
                    "EVAL_JUDGE_PROVIDER": "tencent-tokenhub",
                    "EVAL_JUDGE_MODEL": "hy4-flash",
                },
                clear=True,
            ):
                ext = resolve_model_spec(
                    "extractor",
                    overrides={"model": "cli-model"},
                    file_config=file_cfg,
                )
                self.assertEqual(ext.provider, "openai-compat")
                self.assertEqual(ext.model, "cli-model")
                self.assertEqual(ext.model_heavy, "file-heavy")
                self.assertEqual(ext.base_url, "https://file.example/v1")
                self.assertEqual(ext.api_key_env, "EVAL_EXTRACTOR_API_KEY")
                self.assertEqual(ext.input_price_per_1m, 0.25)

                judge = resolve_model_spec("judge", file_config=file_cfg)
                self.assertEqual(judge.provider, "tencent-tokenhub")
                self.assertEqual(judge.model, "hy4-flash")
                self.assertEqual(judge.api_key_env, "TOKENHUB_API_KEY")

                reader = resolve_model_spec("reader", file_config=file_cfg)
                self.assertEqual(reader.provider, "ollama")
                self.assertEqual(reader.model, "qwen3:4b")

    def test_json_config_and_sanitized_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cred = Path(tmp) / "secret.key"
            cred.write_text("super-secret-value\n", encoding="utf-8")
            cfg_path = Path(tmp) / "models.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "models": {
                            "reader": {
                                "provider": "openai-compat",
                                "base_url": "https://api.example.invalid/v1/",
                                "model": "gpt-reader",
                                "credential_file": str(cred),
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_model_config(cfg_path)
            spec = resolve_model_spec("reader", file_config=loaded)
            manifest = spec.to_manifest()
            serialized = json.dumps(manifest)
            self.assertNotIn("super-secret-value", serialized)
            self.assertNotIn(str(cred), serialized)
            self.assertTrue(manifest["has_credential_file"])
            self.assertIsNotNone(manifest["endpoint_id"])

            built = build_client(spec)
            self.assertEqual(built.model, "gpt-reader")

    def test_url_and_provider_validation(self) -> None:
        with self.assertRaises(ValueError):
            ModelSpec(
                role="judge",
                provider="openai-compat",
                model="m",
                base_url="http://remote.example/v1",
            )
        with self.assertRaises(ValueError):
            ModelSpec(
                role="judge",
                provider="openai-compat",
                model="m",
                base_url="https://user:pass@remote.example/v1",
            )
        local = ModelSpec(
            role="reader",
            provider="openai-compat",
            model="local-m",
            base_url="http://127.0.0.1:8000/v1",
        )
        built = build_client(local)
        self.assertEqual(built.model, "local-m")

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                client("judge", "openai-compat", "m", base_url="https://ok.example/v1")


class MeteringTests(unittest.TestCase):
    def test_mode_breakdown_survives_worker_merge_without_counting_reasoning_twice(
        self,
    ):
        acc = UsageAccumulator(output_price_per_1m=1.0)
        for mode, tokens, ms in [
            ("off", 0, 13),
            ("high", 200, 750),
            ("high", None, 250),
        ]:
            worker = UsageAccumulator(output_price_per_1m=1.0)
            worker.record(
                latency_ms=ms,
                usage={
                    "prompt_tokens": 10,
                    "completion_tokens": 300,
                    "reasoning_tokens": tokens,
                },
                reasoning={"stage": "candidate", "requested": mode, "status": "sent"},
            )
            acc.merge(worker.snapshot())
        summary = acc.summary()
        self.assertEqual((summary["total_tokens"], summary["cost_usd"]), (930, 0.0009))
        self.assertEqual(summary["reasoning_tokens"], 200)
        self.assertEqual(summary["reasoning_reported_calls"], 2)
        groups = summary["by_reasoning"]
        self.assertEqual(groups["candidate/off/sent"]["reasoning_tokens"], 0)
        self.assertEqual(groups["candidate/high/sent"]["total_latency_ms"], 1000)
        self.assertEqual(groups["candidate/high/sent"]["reasoning_reported_calls"], 1)

    def test_usage_accumulator_thread_safety_cost_and_percentiles(self) -> None:
        acc = UsageAccumulator(input_price_per_1m=2.0, output_price_per_1m=4.0)

        def worker(i: int) -> None:
            acc.record(
                latency_ms=float(i + 1),
                usage={"prompt_tokens": 500, "completion_tokens": 250},
                error_occurred=(i == 0),
            )

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        acc.record(latency_ms=100.0, usage=None, error_occurred=False)

        summary = acc.summary()
        self.assertEqual(summary["calls"], 21)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["prompt_tokens"], 10_000)
        self.assertEqual(summary["completion_tokens"], 5_000)
        self.assertEqual(summary["total_tokens"], 15_000)
        self.assertEqual(summary["usage_missing_calls"], 1)
        # 10k * 2.0 / 1M + 5k * 4.0 / 1M = 0.02 + 0.02 = 0.04
        self.assertAlmostEqual(summary["cost_usd"], 0.04, places=6)
        self.assertIsNotNone(summary["p50_latency_ms"])
        self.assertIsNotNone(summary["p95_latency_ms"])
        self.assertGreaterEqual(summary["p95_latency_ms"], summary["p50_latency_ms"])

    def test_metered_openai_compat_retries_heavy_tier_and_redacts(self) -> None:
        c = MeteredOpenAICompatClient(
            base_url="https://api.example.invalid/v1",
            model="light-m",
            model_heavy="heavy-m",
            api_key="secret-token-xyz",
            json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
            max_retries=1,
            retry_backoff_seconds=0.0,
        )
        seen_bodies = []

        def fake_urlopen(req, timeout=0):
            seen_bodies.append(json.loads(req.data.decode("utf-8")))
            if len(seen_bodies) == 1:
                raise HTTPError(
                    req.full_url,
                    429,
                    "Too Many Requests",
                    {},
                    io.BytesIO(b"rate limit secret-token-xyz"),
                )
            return _FakeResponse(
                {
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 30,
                        "total_tokens": 150,
                    },
                }
            )

        spec = ModelSpec(
            role="extractor",
            provider="openai-compat",
            model="light-m",
            model_heavy="heavy-m",
            base_url="https://api.example.invalid/v1",
            input_price_per_1m=1.0,
            output_price_per_1m=2.0,
        )
        metered = MeteredLLMClient(c, spec=spec)
        with patch(
            "memory_evals.providers.openai_compat.request.urlopen",
            side_effect=fake_urlopen,
        ):
            out = metered.call_llm("hi", tier="heavy", response_format="json")

        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(len(seen_bodies), 2)
        self.assertEqual(seen_bodies[0]["model"], "heavy-m")
        self.assertEqual(seen_bodies[0]["response_format"]["type"], "json_schema")
        summary = metered.usage_summary()
        self.assertEqual(summary["calls"], 1)
        self.assertEqual(summary["prompt_tokens"], 120)
        self.assertEqual(summary["completion_tokens"], 30)

        def bad_urlopen(req, timeout=0):
            raise HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(b"leaked secret-token-xyz"),
            )

        with patch(
            "memory_evals.providers.openai_compat.request.urlopen",
            side_effect=bad_urlopen,
        ):
            with self.assertRaises(LLMClientError) as ctx:
                metered.call_llm("fail")
        self.assertNotIn("secret-token-xyz", str(ctx.exception))
        self.assertEqual(metered.usage_summary()["errors"], 1)

    def test_ollama_and_tencent_record_last_usage(self) -> None:
        ollama = OllamaClient("qwen3:4b")
        with patch(
            "memory_evals.providers.ollama.urlopen",
            return_value=_FakeResponse(
                {
                    "done": True,
                    "message": {"content": "ok"},
                    "prompt_eval_count": 42,
                    "eval_count": 11,
                }
            ),
        ):
            self.assertEqual(ollama.call_llm("hello"), "ok")
        self.assertEqual(
            ollama.last_usage,
            {"prompt_tokens": 42, "completion_tokens": 11, "total_tokens": 53},
        )

        th = TencentTokenHubClient("hy4-flash", api_key="std-test-key")
        mock_conn = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = json.dumps(
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 25,
                    "total_tokens": 125,
                },
            }
        ).encode("utf-8")
        mock_conn.getresponse.return_value = mock_resp
        with patch(
            "memory_evals.providers.tencent._connection", return_value=mock_conn
        ):
            self.assertEqual(th.call_llm("hello"), "ok")
        self.assertEqual(
            th.last_usage,
            {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
        )
