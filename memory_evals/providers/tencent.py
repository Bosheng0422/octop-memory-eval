# 腾讯云标准 TokenHub 模型适配，管理鉴权、HTTPS 和输出格式。

"""Tencent Cloud TokenHub mainland pay-as-you-go Chat Completions transport.

API guide: https://cloud.tencent.com/document/product/1823/130078
Chat options: https://cloud.tencent.com/document/product/1823/135872
Thinking modes: https://cloud.tencent.com/document/product/1823/131208
"""

import base64
import http.client
import json
import os
import ssl
from urllib.parse import unquote, urlsplit
from urllib.request import getproxies_environment, proxy_bypass_environment

from octop_memory.ports.llm import LLMClientError

from memory_evals.providers.metering import normalize_usage
from memory_evals.providers.reasoning import ReasoningAdapter

_HOST = "tokenhub.tencentmaas.com"
TOKENHUB_BASE_URL = f"https://{_HOST}/v1"
DEFAULT_TENCENT_MODEL = "hy4-flash"


def _connection(timeout=180):
    proxies = getproxies_environment()
    proxy_url = proxies.get("https") or proxies.get("all")
    if not proxy_url or proxy_bypass_environment(f"{_HOST}:443", proxies):
        return http.client.HTTPSConnection(_HOST, timeout=timeout)

    proxy = urlsplit(proxy_url if "://" in proxy_url else "http://" + proxy_url)
    if proxy.scheme != "http":
        raise LLMClientError(
            "Tencent TokenHub expects an HTTP CONNECT proxy (http://) in HTTPS_PROXY; "
            "the configured proxy transport is unsupported"
        )
    if (
        not proxy.hostname
        or proxy.path not in ("", "/")
        or proxy.query
        or proxy.fragment
    ):
        raise LLMClientError("Invalid HTTPS_PROXY URL for Tencent TokenHub")
    connect_headers = {}
    if proxy.username is not None:
        credentials = f"{unquote(proxy.username)}:{unquote(proxy.password or '')}"
        token = base64.b64encode(credentials.encode()).decode("ascii")
        connect_headers["Proxy-Authorization"] = "Basic " + token
    # HTTPSConnection connects to the HTTP proxy, sends CONNECT, then verifies
    # TLS for the tunnel destination using system trust (including cloud CAs).
    conn = http.client.HTTPSConnection(
        proxy.hostname,
        proxy.port or 80,
        timeout=timeout,
        context=ssl.create_default_context(),
    )
    conn.set_tunnel(_HOST, 443, headers=connect_headers)
    return conn


class TencentTokenHubClient(ReasoningAdapter):
    """A synchronous LLMClient with a fixed HTTPS origin and one attempt per call."""

    def __init__(
        self,
        model=DEFAULT_TENCENT_MODEL,
        *,
        api_key=None,
        json_schema=None,
        timeout_seconds=180,
        native=False,
    ):
        key = os.environ.get("TOKENHUB_API_KEY", "") if api_key is None else api_key
        key = key.strip()
        if not key:
            raise LLMClientError("Tencent TokenHub requires TOKENHUB_API_KEY")
        if key.startswith("sk-tp-"):
            raise LLMClientError(
                "Personal Token Plan keys are for interactive tools. Use a standard TokenHub API key."
            )
        if not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
            raise LLMClientError(
                "TOKENHUB_API_KEY contains an invalid header character"
            )
        self._api_key = key
        self.timeout_seconds = timeout_seconds
        self.native = native
        self.model = model
        self.json_schema = json_schema
        self.calls = 0
        self.last_usage = None

    def _request(self, path, payload=None):
        # HTTPSConnection never follows redirects. A POST timeout may occur
        # after billing, so transport failures propagate without a replay.
        conn = None
        method = "GET" if payload is None else "POST"
        try:
            conn = _connection(self.timeout_seconds)
            conn.request(
                method,
                path,
                body=None if payload is None else json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": "Bearer " + self._api_key,
                    "Content-Type": "application/json",
                },
            )
            response = conn.getresponse()
            if response.status != 200:
                hint = {
                    401: "check the standard TokenHub API key",
                    403: "check service activation and model permissions",
                    404: "check the service and model availability",
                    429: "service quota or rate limit reached",
                }.get(response.status, "request rejected by TokenHub")
                raise LLMClientError(
                    f"TokenHub {method} {path}: HTTP {response.status} ({hint})"
                )
            result = json.loads(response.read())
        except (OSError, http.client.HTTPException, ValueError):
            # Exception text, response bodies, and headers may contain private
            # material. Only the fixed method/path and outcome leave the client.
            raise LLMClientError(
                f"TokenHub {method} {path}: transport or JSON response failure"
            ) from None
        finally:
            if conn is not None:
                conn.close()
        if not isinstance(result, dict) or "error" in result:
            raise LLMClientError(
                f"TokenHub {method} {path}: invalid or unsuccessful API response"
            )
        return result

    def preflight(self):
        """Authenticate and check that the selected model is currently online."""
        # 从模型列表确认选定模型可用，再进入需要生成内容的调用。
        listing = self._request("/v1/models")
        models = listing.get("data")
        if not isinstance(models, list):
            raise LLMClientError("TokenHub /models returned an invalid model list")
        for model in models:
            if isinstance(model, dict) and model.get("id") == self.model:
                if model.get("status") == "online":
                    return {"id": self.model, "status": "online"}
                break
        raise LLMClientError(
            "The requested model is not listed as online by TokenHub /models"
        )

    def call_llm(
        self,
        prompt,
        *,
        tier="light",
        system=None,
        max_tokens=None,
        temperature=None,
        response_format="text",
        memory_policy=None,
    ) -> str:
        # 抽取、作答和评分共用这个入口，各阶段自行传入提示词和输出格式。
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0 if temperature is None else temperature,
            "max_tokens": 4096 if max_tokens is None else max_tokens,
            "stream": False,
        }
        if self.native:
            if temperature is None:
                del payload["temperature"]
            if max_tokens is None:
                del payload["max_tokens"]
        elif self.model in ("hy4-flash", "hy4", "hy4-preview", "hy3"):
            payload["thinking"] = {"type": "disabled"}
        payload.update(self.reasoning_body(self.model, memory_policy))
        if response_format == "json":
            payload["response_format"] = (
                {
                    "type": "json_schema",
                    "json_schema": {"name": "evaluation", "schema": self.json_schema},
                }
                if self.json_schema is not None
                else {"type": "json_object"}
            )
        elif response_format != "text":
            raise ValueError("Unknown LLMClient response_format")

        self.calls += 1
        self.last_usage = None
        self.last_finish_reason = None
        result = self._request("/v1/chat/completions", payload)
        self.last_usage = normalize_usage(result.get("usage"))
        try:
            choice = result["choices"][0]
            reason = choice["finish_reason"]
        except (KeyError, IndexError, TypeError):
            raise LLMClientError("TokenHub returned an invalid completion") from None
        self.last_finish_reason = reason
        if reason == "length":
            raise LLMClientError("TokenHub completion reached the output token limit")
        # 输出预算可能在产生任何可见内容前耗尽，此时 message 也可能为空。
        try:
            content = choice["message"]["content"]
        except (KeyError, TypeError):
            raise LLMClientError("TokenHub returned an invalid completion") from None
        if reason != "stop" or not isinstance(content, str) or not content.strip():
            raise LLMClientError("TokenHub did not return a complete text answer")
        if self._api_key in content:
            raise LLMClientError(
                "TokenHub returned authentication material in a completion"
            )
        return content
