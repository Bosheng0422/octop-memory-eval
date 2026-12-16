"""OpenAI-compatible transport and structured response formats."""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any, Literal
from urllib import error, request

from octop_memory.ports import llm
from octop_memory.ports.llm import LLMClientError, LLMTier

from .metering import normalize_usage
from .reasoning import ReasoningAdapter

_RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}


class MeteredOpenAICompatClient(ReasoningAdapter):
    """OpenAI-compatible client supporting json_schema, heavy tier, and token usage."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        model_heavy: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "OCTOPMEMORY_LLM_API_KEY",
        json_schema: dict[str, Any] | None = None,
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        default_temperature: float | None = None,
        default_max_tokens: int | None = None,
        native: bool = False,
    ) -> None:
        if not base_url:
            raise LLMClientError("MeteredOpenAICompatClient: base_url is required")
        if not model:
            raise LLMClientError("MeteredOpenAICompatClient: model is required")
        self._base_url = base_url.rstrip("/")
        self.model = model
        self._models: dict[LLMTier, str] = {
            "light": model,
            "heavy": model_heavy or model,
        }
        self._json_schema = json_schema
        # Mirror the loaded library. 1.0.8 still hands partial text to its parser.
        self._length_error = (
            getattr(llm, "LLMOutputLimitError", None) if native else None
        )
        self._timeout = float(timeout_seconds)
        self._max_retries = max(0, int(max_retries))
        self._backoff = float(retry_backoff_seconds)
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens
        if api_key is not None:
            self._api_key: str | None = api_key
        else:
            self._api_key = os.environ.get(api_key_env) or None
        self.endpoint_id = hashlib.sha256(self._base_url.encode("utf-8")).hexdigest()[
            :16
        ]
        self.calls = 0
        self.last_usage: dict[str, int] | None = None

    def call_llm(
        self,
        prompt: str,
        *,
        tier: LLMTier = "light",
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: Literal["text", "json"] = "text",
        memory_policy: Any = None,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {
            "model": self._models.get(tier, self._models["light"]),
            "messages": messages,
            "stream": False,
        }
        body.update(self.reasoning_body(body["model"], memory_policy))
        eff_temp = self._default_temperature if temperature is None else temperature
        if eff_temp is not None:
            body["temperature"] = float(eff_temp)
        eff_max = self._default_max_tokens if max_tokens is None else max_tokens
        if eff_max is not None:
            body["max_tokens"] = int(eff_max)
        if response_format == "json":
            if self._json_schema is not None:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "evaluation",
                        "schema": self._json_schema,
                    },
                }
            else:
                body["response_format"] = {"type": "json_object"}
        elif response_format != "text":
            raise ValueError("Unknown LLMClient response_format")

        url = f"{self._base_url}/chat/completions"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}

        self.last_usage = None
        self.last_finish_reason = None
        last_error: LLMClientError | None = None
        for attempt in range(1 + self._max_retries):
            if attempt > 0 and self._backoff > 0:
                time.sleep(self._backoff * (2 ** (attempt - 1)))
            req = request.Request(url, data=data, headers=headers, method="POST")
            if self._api_key:
                req.add_unredirected_header("Authorization", f"Bearer {self._api_key}")
            self.calls += 1
            try:
                with request.urlopen(req, timeout=self._timeout) as resp:
                    payload_bytes = resp.read()
            except error.HTTPError as exc:
                excerpt = ""
                try:
                    excerpt = exc.read().decode("utf-8", errors="replace")[:500]
                except (OSError, TimeoutError, UnicodeError, ValueError):
                    excerpt = ""
                if self._api_key and self._api_key in excerpt:
                    excerpt = excerpt.replace(self._api_key, "[REDACTED]")
                if self._length_error and self._length_error.matches_gateway_response(
                    exc.code, excerpt
                ):
                    self.last_finish_reason = "length"
                    raise self._length_error(
                        "OpenAICompatClient: finish_reason=length"
                    ) from exc
                last_error = LLMClientError(
                    f"OpenAICompatClient: HTTP {exc.code} from {url}: {exc.reason}. "
                    f"Response body excerpt: {excerpt!r}"
                )
                if exc.code in _RETRYABLE_HTTP_STATUS:
                    continue
                raise last_error from exc
            except TimeoutError as exc:
                last_error = LLMClientError(
                    f"OpenAICompatClient: request to {url} timed out after {self._timeout}s"
                )
                if attempt < self._max_retries:
                    continue
                raise last_error from exc
            except error.URLError as exc:
                last_error = LLMClientError(
                    f"OpenAICompatClient: network error reaching {url}: {exc.reason}"
                )
                if attempt < self._max_retries:
                    continue
                raise last_error from exc

            content, usage = self._parse_completion(payload_bytes)
            self.last_usage = usage
            return content

        assert last_error is not None
        raise last_error

    def _parse_completion(
        self, payload_bytes: bytes
    ) -> tuple[str, dict[str, int] | None]:
        try:
            payload = json.loads(payload_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise LLMClientError(
                f"OpenAICompatClient: non-JSON response: {payload_bytes[:300]!r}"
            ) from exc
        try:
            choice = payload["choices"][0]
            self.last_finish_reason = (
                choice.get("finish_reason") if isinstance(choice, dict) else None
            )
            self.last_usage = normalize_usage(payload.get("usage"))
            if self._length_error and self.last_finish_reason == "length":
                raise self._length_error("OpenAICompatClient: finish_reason=length")
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMClientError(
                f"OpenAICompatClient: unexpected response shape: {payload!r}"
            ) from exc
        if not isinstance(content, str):
            raise LLMClientError(
                f"OpenAICompatClient: message.content is not a string: {content!r}"
            )
        if self._api_key and self._api_key in content:
            raise LLMClientError(
                "OpenAICompatClient returned authentication material in a completion"
            )
        return content, self.last_usage
