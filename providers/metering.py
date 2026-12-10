"""Thread-safe token/latency/cost metering and OpenAI-compatible transport."""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from typing import Any, Literal
from urllib import error, request

from octop_memory.ports.llm import LLMClientError, LLMTier

from .config import ModelSpec

_RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}


def _percentile(sorted_values: list[float], pct: float) -> float | None:
    if not sorted_values:
        return None
    idx = max(0, min(len(sorted_values) - 1, math.ceil(len(sorted_values) * pct) - 1))
    return round(sorted_values[idx], 3)


def _normalize_usage(raw: Any) -> dict[str, int] | None:
    if not isinstance(raw, dict):
        return None
    prompt = raw.get("prompt_tokens")
    completion = raw.get("completion_tokens")
    if prompt is None and "prompt_eval_count" in raw:
        prompt = raw.get("prompt_eval_count")
    if completion is None and "eval_count" in raw:
        completion = raw.get("eval_count")
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return None
    total = raw.get("total_tokens")
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total if isinstance(total, int) else prompt + completion,
    }


class UsageAccumulator:
    """Thread-safe accumulator for LLM call counts, tokens, latency, and cost."""

    def __init__(
        self,
        *,
        input_price_per_1m: float = 0.0,
        output_price_per_1m: float = 0.0,
    ) -> None:
        self._lock = threading.Lock()
        self.input_price_per_1m = float(input_price_per_1m)
        self.output_price_per_1m = float(output_price_per_1m)
        self.calls = 0
        self.errors = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.usage_missing_calls = 0
        self.latencies_ms: list[float] = []

    def record(
        self,
        *,
        latency_ms: float,
        usage: dict[str, int] | None = None,
        error_occurred: bool = False,
    ) -> None:
        norm = _normalize_usage(usage)
        with self._lock:
            self.calls += 1
            if error_occurred:
                self.errors += 1
            self.latencies_ms.append(float(latency_ms))
            if norm is None:
                self.usage_missing_calls += 1
            else:
                self.prompt_tokens += norm["prompt_tokens"]
                self.completion_tokens += norm["completion_tokens"]
                self.total_tokens += norm["total_tokens"]

    def cost_usd(self) -> float:
        cost = (self.prompt_tokens / 1_000_000.0) * self.input_price_per_1m + (
            self.completion_tokens / 1_000_000.0
        ) * self.output_price_per_1m
        return round(cost, 6)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            ordered = sorted(self.latencies_ms)
            return {
                "calls": self.calls,
                "errors": self.errors,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "usage_missing_calls": self.usage_missing_calls,
                "cost_usd": self.cost_usd(),
                "total_latency_ms": round(sum(ordered), 3),
                "p50_latency_ms": _percentile(ordered, 0.50),
                "p95_latency_ms": _percentile(ordered, 0.95),
            }


class MeteredOpenAICompatClient:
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
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        self.last_usage = None
        last_error: LLMClientError | None = None
        for attempt in range(1 + self._max_retries):
            if attempt > 0 and self._backoff > 0:
                time.sleep(self._backoff * (2 ** (attempt - 1)))
            req = request.Request(url, data=data, headers=headers, method="POST")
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
            content = payload["choices"][0]["message"]["content"]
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
        return content, _normalize_usage(payload.get("usage"))


class MeteredLLMClient:
    """Wrapper around any LLMClient that tracks calls, tokens, latency, and cost."""

    def __init__(
        self,
        inner: Any,
        *,
        spec: ModelSpec | None = None,
        model: str | None = None,
        input_price_per_1m: float = 0.0,
        output_price_per_1m: float = 0.0,
    ) -> None:
        self._inner = inner
        self.spec = spec
        self.model = (
            model or getattr(inner, "model", None) or (spec.model if spec else "")
        )
        self.endpoint_id = getattr(inner, "endpoint_id", None) or (
            spec.endpoint_id if spec else None
        )
        in_price = spec.input_price_per_1m if spec else input_price_per_1m
        out_price = spec.output_price_per_1m if spec else output_price_per_1m
        self.accumulator = UsageAccumulator(
            input_price_per_1m=in_price,
            output_price_per_1m=out_price,
        )
        self.last_usage: dict[str, int] | None = None

    @property
    def calls(self) -> int:
        return self.accumulator.calls

    @property
    def truncation_events(self) -> list[dict[str, Any]]:
        return getattr(self._inner, "truncation_events", [])

    def call_llm(
        self,
        prompt: str,
        *,
        tier: LLMTier = "light",
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: Literal["text", "json"] = "text",
    ) -> str:
        eff_temp = (
            self.spec.temperature
            if temperature is None and self.spec is not None
            else temperature
        )
        eff_max = (
            self.spec.max_tokens
            if max_tokens is None and self.spec is not None
            else max_tokens
        )
        start = time.perf_counter()
        self.last_usage = None
        try:
            text = self._inner.call_llm(
                prompt,
                tier=tier,
                system=system,
                max_tokens=eff_max,
                temperature=eff_temp,
                response_format=response_format,
            )
        except Exception:
            elapsed = (time.perf_counter() - start) * 1000.0
            self.accumulator.record(latency_ms=elapsed, usage=None, error_occurred=True)
            raise
        elapsed = (time.perf_counter() - start) * 1000.0
        usage = _normalize_usage(getattr(self._inner, "last_usage", None))
        self.last_usage = usage
        self.accumulator.record(latency_ms=elapsed, usage=usage, error_occurred=False)
        return text

    def usage_summary(self) -> dict[str, Any]:
        return self.accumulator.summary()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
