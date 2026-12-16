# 本地 Ollama 模型适配，包含结构化提炼回复修复和截断拆批。

"""A local Ollama implementation of octop-memory's synchronous LLMClient."""

import json
import re
from datetime import datetime
from functools import partial
from http.client import IncompleteRead
from time import sleep
from typing import get_args
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from octop_memory.pipeline.episode.prompts import render_episode_prompt
from octop_memory.pipeline.extractor.prompts import render_prompt
from octop_memory.ports.llm import LLMClientError
from octop_memory.types import (
    CandidateType,
    ConfidenceLevel,
    EntityType,
    ImportanceLevel,
    RecommendedAction,
)

from memory_evals.providers.metering import normalize_usage
from memory_evals.providers.reasoning import ReasoningAdapter

_MAX_SPLIT_DEPTH = 4
_PARSE_RETRY_MARKER = "\n\n----\nYour previous response was not valid JSON."


def _candidate_retry_schema():
    # 重试时用 Octop 候选字段的类型收紧 JSON 结构。具体断言、建议动作和证据仍由模型生成。
    # Mirror the required fields read by the stock Candidate parser. The
    # model supplies every value, including actual sources and assertions.
    def enum(literal):
        return {"type": "string", "enum": list(get_args(literal))}

    def record(fields):
        return {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }

    string = {"type": "string"}
    item = record(
        {
            "candidate_type": enum(CandidateType),
            "title": string,
            "assertion": string,
            "verbatim_quote": string,
            "quote_event_id": string,
            "subject": record({"name": string, "entity_type": enum(EntityType)}),
            "source_refs": {"type": "array", "items": string},
            "confidence": enum(ConfidenceLevel),
            "importance": enum(ImportanceLevel),
            "recommended_action": enum(RecommendedAction),
            "promotion_reason": string,
        }
    )
    return record({"candidates": {"type": "array", "items": item}})


def _extraction_batch(prompt):
    """Recognize the exact upstream first-pass prompt, including its configured limit."""
    prefix, sep, tail = prompt.partition("\nINPUT (raw events to extract from):\n")
    encoded, end, trailing = tail.rpartition("\n\nOUTPUT:\n")
    limit = re.search(
        r"^- HARD LIMIT: at most ([1-9]\d*) (candidates|episodes)\b",
        prefix,
        re.MULTILINE,
    )
    if not sep or not end or trailing or not limit:
        return None
    key = limit[2]
    renderer = (
        partial(render_prompt, max_candidates=int(limit[1]))
        if key == "candidates"
        else partial(render_episode_prompt, max_episodes=int(limit[1]))
    )
    if renderer(encoded) != prompt:
        return None
    try:
        events = json.loads(encoded)
    except ValueError:
        return None
    if not isinstance(events, list) or not all(
        isinstance(e, dict)
        and all(
            isinstance(e.get(k), str)
            for k in ("event_id", "event_type", "content", "timestamp")
        )
        for e in events
    ):
        return None
    return key, renderer, events


def _split_at(events):
    # 1.0.5 commonly provides newest-first events. In that order an exchange
    # ends with its user message; in chronological order it starts with one.
    first = datetime.fromisoformat(events[0]["timestamp"])
    last = datetime.fromisoformat(events[-1]["timestamp"])
    within_exchange = (
        ("assistant_message", "user_message")
        if first > last
        else ("user_message", "assistant_message")
    )
    boundaries = [
        i
        for i in range(1, len(events))
        if (events[i - 1]["event_type"], events[i]["event_type"]) != within_exchange
    ]
    return min(
        boundaries or range(1, len(events)), key=lambda i: abs(2 * i - len(events))
    )


def _completed_items(content, key, other_ids):
    fence = re.fullmatch(
        r"```(?:json)?\s*\n(.*?)\n```", content.strip(), re.DOTALL | re.IGNORECASE
    )
    try:
        result = json.loads(fence[1] if fence else content)
    except ValueError as exc:
        raise LLMClientError(
            f"Split extraction did not return complete JSON for {key}"
        ) from exc
    items = result.get(key) if isinstance(result, dict) else None
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise LLMClientError(f"Split extraction expected a {key} list of objects")
    # The upstream validator sees both halves after concatenation. A wrong
    # citation into the *other* half would otherwise pass that broader check.
    for item in items:
        refs = item.get("source_refs")
        refs = refs if isinstance(refs, list) else []
        if any(
            isinstance(ref, str) and ref in other_ids
            for ref in [item.get("quote_event_id"), *refs]
        ):
            raise LLMClientError(
                f"Split {key} output cites an event from a different batch"
            )
    return items


class OllamaClient(ReasoningAdapter):
    def __init__(
        self,
        model: str,
        *,
        json_schema=None,
        recover_extraction: bool = False,
        native: bool = False,
        timeout_seconds=720,
        retry=True,
    ):
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.native = native
        self.retry = retry and not native
        self.json_schema = json_schema
        self.calls = 0
        self.incomplete_responses = 0
        self.recover_extraction = recover_extraction and not native
        self.truncation_events = []
        self.last_usage = None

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
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "num_ctx": 16384,
                "num_predict": max_tokens or 4096,
                "repeat_penalty": 1.1,
                "temperature": 0 if temperature is None else temperature,
                "seed": 42,
            },
        }
        if self.native:
            # Pass through only sampling options supplied by octop-memory.
            payload["options"] = {
                k: v
                for k, v in (("num_predict", max_tokens), ("temperature", temperature))
                if v is not None
            }
        elif "qwen3" in self.model.lower():
            payload["think"] = False
        payload.update(self.reasoning_body(self.model, memory_policy, ollama=True))
        if response_format == "json":
            payload["format"] = self.json_schema or "json"
            if self.recover_extraction and _PARSE_RETRY_MARKER in prompt:
                original, _, _ = prompt.partition(_PARSE_RETRY_MARKER)
                batch = _extraction_batch(original)
                if batch is not None and batch[0] == "candidates":
                    payload["format"] = _candidate_retry_schema()
        self.last_usage = None
        self.last_finish_reason = None
        return self._generate(payload, tier, depth=0)

    def _generate(self, payload, tier, depth):
        req = Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        # A cancelled generation sometimes arrives as HTTP 200 with done=false.
        # Retry that transport failure once before surfacing it to the library.
        for attempt in range(2 if self.retry else 1):
            self.calls += 1
            try:
                with urlopen(req, timeout=self.timeout_seconds) as response:
                    result = json.load(response)
            except (OSError, ValueError, IncompleteRead) as exc:
                if (
                    self.retry
                    and attempt == 0
                    and (
                        not isinstance(exc, HTTPError)
                        or exc.code in {429, 500, 502, 503, 504}
                    )
                ):
                    sleep(1)
                    continue
                raise LLMClientError(f"Ollama request failed: {exc}") from exc
            self.last_finish_reason = result.get("done_reason")
            self.last_usage = normalize_usage(result)
            if self.last_finish_reason == "length":
                if self.recover_extraction and payload.get("format"):
                    original = payload["messages"][-1]["content"].partition(
                        _PARSE_RETRY_MARKER
                    )[0]
                    batch = _extraction_batch(original)
                    if batch is not None:
                        return self._retry_split(batch, payload, tier, depth)
                raise LLMClientError("Ollama reached the generation token limit")
            if result.get("done"):
                content = result.get("message", {}).get("content", "")
                # Some Qwen templates put the reasoning prefix in content even
                # when thinking was disabled. Forward the visible completion only.
                if (
                    not self.native
                    and "qwen3" in self.model.lower()
                    and "</think>" in content
                ):
                    content = content.rsplit("</think>", 1)[1].strip()
                if content.strip():
                    return content
                raise LLMClientError("Ollama returned empty output")
            self.incomplete_responses += 1
        raise LLMClientError(f"Ollama did not finish the {tier} request")

    def _retry_split(self, batch, payload, tier, depth):
        # 输出超出 token 上限时，将同批原话拆开重试，再把结构化结果合并交回 Octop。
        key, renderer, events = batch
        record = {
            "key": key,
            "input_events": len(events),
            "retry_sizes": [],
            "depth": depth,
            "outcome": "failed",
        }
        self.truncation_events.append(record)
        if len(events) < 2:
            record["outcome"] = "unsplittable"
            raise LLMClientError(
                f"Ollama reached the generation token limit on an indivisible {key} batch"
            )
        if depth >= _MAX_SPLIT_DEPTH:
            record["outcome"] = "depth_limit"
            raise LLMClientError(
                f"Ollama reached the generation token limit at split depth {depth} for {key}"
            )
        index = _split_at(events)
        record["retry_sizes"] = [index, len(events) - index]
        combined = []
        left, right = events[:index], events[index:]
        for half, other in ((left, right), (right, left)):
            prompt = renderer(json.dumps(half, ensure_ascii=False, indent=2))
            messages = [*payload["messages"][:-1], {"role": "user", "content": prompt}]
            content = self._generate({**payload, "messages": messages}, tier, depth + 1)
            combined.extend(
                _completed_items(content, key, {e["event_id"] for e in other})
            )
        record.update(outcome="complete", output_items=len(combined))
        return json.dumps({key: combined}, ensure_ascii=False)


class ConstrainedOllama(OllamaClient):
    """Restrict only JSON shape and evidence IDs, never supply facts or decisions."""

    def _generate(self, payload, tier, depth):
        prompt = payload["messages"][-1]["content"].partition(_PARSE_RETRY_MARKER)[0]
        batch = _extraction_batch(prompt)
        if batch and batch[0] == "candidates" and batch[2]:
            schema = _candidate_retry_schema()
            fields = schema["properties"]["candidates"]["items"]["properties"]
            ref = {"type": "string", "enum": [e["event_id"] for e in batch[2]]}
            fields["source_refs"] = {"type": "array", "items": ref, "minItems": 1}
            fields["quote_event_id"] = ref
            payload = {**payload, "format": schema}
        return super()._generate(payload, tier, depth)
