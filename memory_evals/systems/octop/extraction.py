"""Observe native extraction, including degraded results returned by the library."""

import re
from contextlib import nullcontext

from memory_evals.core.system import ExtractionUnavailable
from memory_evals.providers.metering import MeteredLLMClient

from .defaults import extraction_budget


def failure_kind(reason):
    if not reason:
        return None
    text = reason.lower()
    if "reasoning_budget_exhausted" in text:
        return "reasoning_exhausted"
    status = re.search(r"\bHTTP(?: Error)? (\d{3})\b", reason)
    if status:
        return f"HTTP {status[1]}"
    if text.startswith("parse failed") or "parse error" in text:
        return "parse"
    if "token limit" in text or "finish_reason=length" in text:
        return "length"
    if "timed out" in text or "timeout" in text:
        return "timeout"
    return "service_error"


def extract_session(runtime, session_id, client):
    # The run owns the input boundary. Octop owns every extraction setting.
    observer = (
        client.observe_calls()
        if isinstance(client, MeteredLLMClient)
        else nullcontext([])
    )
    with observer as calls:
        result = runtime.extract({"session_id": session_id})
    # Return native counts, without persisting arbitrary provider errors.
    result = dict(result)
    result["requests"] = calls
    result["max_tokens"] = (
        calls[0]["max_tokens"] if calls else extraction_budget()["max_tokens"]
    )
    result["failure_reason"] = failure_kind(result.get("failure_reason"))
    if result.get("episodes"):
        episode = result["episodes"] = dict(result["episodes"])
        episode["failure_reason"] = failure_kind(episode.get("failure_reason"))
    # A truncated/invalid answer is a measured model outcome. Keep captured raw
    # events and the original question cutoff, even when no candidate was saved.
    if result["failure_reason"] not in (None, "length", "parse", "reasoning_exhausted"):
        raise ExtractionUnavailable(result)
    return result
