"""Thread-safe token/latency/cost metering."""

from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager
from typing import Any

from memory_evals.core.progress import emit

from .config import ModelSpec


def _percentile(sorted_values: list[float], pct: float) -> float | None:
    if not sorted_values:
        return None
    idx = max(0, min(len(sorted_values) - 1, math.ceil(len(sorted_values) * pct) - 1))
    return round(sorted_values[idx], 3)


def normalize_usage(raw: Any) -> dict[str, int] | None:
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
        norm = normalize_usage(usage)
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

        self._records = None

    @contextmanager
    def observe_calls(self):
        """Collect metadata for just this session, never messages or model output."""
        previous = self._records
        self._records = []
        try:
            yield self._records
        finally:
            self._records = previous

    @property
    def calls(self) -> int:
        return self.accumulator.calls

    @property
    def truncation_events(self) -> list[dict[str, Any]]:
        return getattr(self._inner, "truncation_events", [])

    def call_llm(self, prompt: str, **options: Any) -> str:
        # Forward octop-memory calls verbatim, including omitted optional keys.
        if self.spec is not None and self.spec.role != "extractor":
            for key in ("temperature", "max_tokens"):
                default = getattr(self.spec, key)
                if options.get(key) is None and default is not None:
                    options[key] = default
        start = time.perf_counter()
        self.last_usage = None
        emit("request")
        ok = False
        try:
            text = self._inner.call_llm(prompt, **options)
            ok = True
            return text
        finally:
            elapsed = (time.perf_counter() - start) * 1000.0
            usage = normalize_usage(getattr(self._inner, "last_usage", None))
            self.last_usage = usage
            self.accumulator.record(
                latency_ms=elapsed, usage=usage, error_occurred=not ok
            )
            reason = getattr(self._inner, "last_finish_reason", None)
            if self._records is not None:
                self._records.append(
                    dict(
                        tier=options.get("tier", "light"),
                        max_tokens=options.get("max_tokens"),
                        temperature=options.get("temperature"),
                        response_format=options.get("response_format", "text"),
                        prompt_chars=len(prompt),
                        latency_ms=round(elapsed, 3),
                        usage=usage,
                        ok=ok,
                        finish_reason=reason
                        if reason in ("stop", "length", "content_filter")
                        else None,
                    )
                )
            emit(
                "response",
                ms=round(elapsed),
                error=int(not ok),
                truncated=int(reason == "length"),
            )

    def usage_summary(self) -> dict[str, Any]:
        return self.accumulator.summary()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
