# 模拟腾讯云传输，验证请求结构、鉴权、错误处理和代理行为。

"""TokenHub wire contract, failure handling and provider selection without network."""

import http.client
import json
import os
import ssl
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from octop_memory.ports.llm import LLMClientError

from memory_evals.halumem.run_medium import clients_for
from memory_evals.halumem.score_operations import _make_judge
from memory_evals.providers.tencent import TencentTokenHubClient


class TencentModelTest(unittest.TestCase):
    def setUp(self):
        self.proxies = self.enterContext(
            patch(
                "memory_evals.providers.tencent.getproxies_environment", return_value={}
            )
        )
        self.connection = self.enterContext(
            patch("memory_evals.providers.tencent.http.client.HTTPSConnection")
        )
        self.conn = self.connection.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200
        self.client = TencentTokenHubClient(api_key="unit-test-private")

    def reply(self, data):
        self.response.read.return_value = json.dumps(data).encode("utf-8")

    def test_token_limit_is_reported_even_without_a_message(self):
        for fields in (
            {},
            {"message": None},
            {"message": {}},
            {"message": {"content": ""}},
        ):
            with self.subTest(fields=fields):
                self.reply({"choices": [{"finish_reason": "length", **fields}]})
                with self.assertRaisesRegex(LLMClientError, "output token limit"):
                    self.client.call_llm("extract", response_format="json")
                self.assertEqual(self.client.last_finish_reason, "length")
        self.reply({"choices": [{"finish_reason": "stop", "message": None}]})
        with self.assertRaisesRegex(LLMClientError, "invalid completion"):
            self.client.call_llm("extract", response_format="json")

    def test_personal_plan_key_rejected_before_network_access(self):
        with self.assertRaisesRegex(LLMClientError, "standard TokenHub"):
            TencentTokenHubClient(api_key="sk-tp-test-placeholder")
        self.connection.assert_not_called()

    def test_runner_reads_service_credential_without_using_environment_key(self):
        self.reply({"data": [{"id": "hy4-flash", "status": "online"}]})
        with TemporaryDirectory() as folder:
            credential = Path(folder) / "tokenhub-key"
            credential.write_bytes(b"from-service-file\n")
            args = Namespace(provider="tencent-tokenhub", credential_file=credential)
            with patch.dict(os.environ, {"TOKENHUB_API_KEY": "from-environment"}):
                clients_for(args, {"judge": "hy4-flash"})
        self.assertEqual(
            self.conn.request.call_args.kwargs["headers"]["Authorization"],
            "Bearer from-service-file",
        )

    def test_preflight_checks_exact_online_model_on_authenticated_fixed_endpoint(self):
        self.reply({"data": [{"id": "hy4-flash", "status": "online"}]})
        self.assertEqual(
            self.client.preflight(), {"id": "hy4-flash", "status": "online"}
        )
        self.connection.assert_called_once_with("tokenhub.tencentmaas.com", timeout=180)
        request = self.conn.request.call_args
        self.assertEqual(request.args, ("GET", "/v1/models"))
        self.assertEqual(
            request.kwargs["headers"]["Authorization"], "Bearer unit-test-private"
        )
        for listing in (
            {"data": [{"id": "hy4-flash", "status": "pre-offline"}]},
            {"data": [{"id": "hy4-flash"}]},
            {"data": [{"id": "hy4", "status": "online"}]},
            {"data": None},
        ):
            with self.subTest(listing=listing):
                self.reply(listing)
                with self.assertRaises(LLMClientError):
                    self.client.preflight()
        self.assertEqual(self.client.calls, 0)

    def test_completion_shape_and_no_reasoning_output(self):
        self.reply(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "42",
                            "reasoning_content": "private thinking",
                        },
                    }
                ]
            }
        )
        self.assertEqual(
            self.client.call_llm(
                "question",
                system="system",
                temperature=0,
                max_tokens=27,
                response_format="json",
            ),
            "42",
        )
        request = self.conn.request.call_args
        self.assertEqual(request.args, ("POST", "/v1/chat/completions"))
        payload = json.loads(request.kwargs["body"])
        self.assertEqual(
            payload,
            {
                "model": "hy4-flash",
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "question"},
                ],
                "temperature": 0,
                "max_tokens": 27,
                "stream": False,
                "response_format": {"type": "json_object"},
                "thinking": {"type": "disabled"},
            },
        )
        schema = {"type": "object", "properties": {"score": {"type": "integer"}}}
        other = TencentTokenHubClient(
            "other-model", api_key="unit-test-private", json_schema=schema
        )
        other.call_llm("Q", response_format="json")
        payload = json.loads(self.conn.request.call_args.kwargs["body"])
        self.assertNotIn("thinking", payload)
        self.assertEqual(payload["response_format"]["json_schema"]["schema"], schema)

    def test_no_redirect_or_retry_or_secret_in_failure(self):
        self.response.status = 307
        self.response.reason = self.response.read.return_value = "unit-test-private"
        with self.assertRaisesRegex(LLMClientError, "HTTP 307") as redirect:
            self.client.call_llm("Q")
        self.assertNotIn("unit-test-private", str(redirect.exception))
        self.response.read.assert_not_called()
        self.conn.request.assert_called_once()
        self.conn.request.reset_mock()
        self.conn.getresponse.side_effect = http.client.RemoteDisconnected(
            "unit-test-private"
        )
        with self.assertRaises(LLMClientError) as failed:
            self.client.call_llm("Q")
        self.assertNotIn("unit-test-private", str(failed.exception))
        self.assertTrue(failed.exception.__suppress_context__)
        self.conn.request.assert_called_once()

    def test_proxy_auth_and_token_are_sent_on_separate_hops(self):
        self.proxies.return_value = {
            "https": "http://alice:pass%40word@configured-proxy.example:8080"
        }
        self.reply({"data": [{"id": "hy4-flash", "status": "online"}]})
        self.client.preflight()
        self.reply(
            {"choices": [{"finish_reason": "stop", "message": {"content": "42"}}]}
        )
        self.assertEqual(self.client.call_llm("question"), "42")
        for connect_call in self.connection.call_args_list:
            self.assertEqual(connect_call.args, ("configured-proxy.example", 8080))
            ctx = connect_call.kwargs["context"]
            self.assertEqual(ctx.verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(ctx.check_hostname)
        for tunnel in self.conn.set_tunnel.call_args_list:
            self.assertEqual(tunnel.args, ("tokenhub.tencentmaas.com", 443))
            self.assertEqual(
                tunnel.kwargs["headers"],
                {"Proxy-Authorization": "Basic YWxpY2U6cGFzc0B3b3Jk"},
            )
        self.assertEqual(
            [c.args for c in self.conn.request.call_args_list],
            [("GET", "/v1/models"), ("POST", "/v1/chat/completions")],
        )
        for call in self.conn.request.call_args_list:
            self.assertEqual(
                call.kwargs["headers"]["Authorization"], "Bearer unit-test-private"
            )
            self.assertNotIn("Proxy-Authorization", call.kwargs["headers"])

    def test_proxy_validation_and_redirect_do_not_leak_or_fall_back(self):
        self.proxies.return_value = {
            "https": "https://user:private-proxy-pass@example.test:8080"
        }
        with self.assertRaisesRegex(LLMClientError, "unsupported") as invalid:
            self.client.preflight()
        self.assertNotIn("private-proxy-pass", str(invalid.exception))
        self.connection.assert_not_called()
        self.proxies.return_value = {
            "https": "http://user:private-proxy-pass@example.test:8080"
        }
        self.response.status = 302
        with self.assertRaisesRegex(LLMClientError, "HTTP 302"):
            self.client.call_llm("do not repeat")
        self.conn.request.assert_called_once()
        self.response.read.assert_not_called()
        self.conn.request.reset_mock()
        self.conn.request.side_effect = OSError("private-proxy-pass unit-test-private")
        with self.assertRaises(LLMClientError) as err:
            self.client.call_llm("do not repeat")
        self.conn.request.assert_called_once()
        self.assertNotIn("private-proxy-pass", str(err.exception))
        self.assertNotIn("unit-test-private", str(err.exception))

    def test_no_proxy_for_fixed_host_uses_direct_tls(self):
        self.proxies.return_value = {
            "https": "http://proxy.example:8080",
            "no": "tokenhub.tencentmaas.com:443",
        }
        self.reply({"data": [{"id": "hy4-flash", "status": "online"}]})
        self.client.preflight()
        self.connection.assert_called_once_with("tokenhub.tencentmaas.com", timeout=180)
        self.conn.set_tunnel.assert_not_called()

    def test_length_content_filter_and_empty_are_failures(self):
        for reason, message in (
            ("length", "partial"),
            ("content_filter", ""),
            ("stop", ""),
            ("stop", "unit-test-private"),
        ):
            with self.subTest(reason=reason, message=message):
                self.reply(
                    {
                        "choices": [
                            {"finish_reason": reason, "message": {"content": message}}
                        ]
                    }
                )
                with self.assertRaises(LLMClientError):
                    self.client.call_llm("test")
        self.assertEqual(self.conn.request.call_count, 4)

    def test_operation_grading_cloud_preflight_and_local_compatibility(self):
        self.reply({"data": [{"id": "hy4-flash", "status": "online"}]})
        with patch.dict(os.environ, {"TOKENHUB_API_KEY": "unit-test-private"}):
            self.assertIsInstance(
                _make_judge(
                    "hy4-flash", "tencent-tokenhub", None, prompt_for_key=False
                ),
                TencentTokenHubClient,
            )
        with patch("memory_evals.providers.ollama.OllamaClient") as local:
            local_client = _make_judge(
                "qwen3:4b", "ollama-local", None, prompt_for_key=False
            )
        self.assertIs(local_client, local.return_value)
        self.conn.request.assert_called_once()


if __name__ == "__main__":
    unittest.main()
