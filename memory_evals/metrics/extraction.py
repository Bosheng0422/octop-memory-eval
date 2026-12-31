"""Count memory outcomes independently of answer quality and judge availability."""

from collections import Counter


def outcome(result):
    """One library pass can contain several calls and nonfatal enrichment failures."""
    if not result.get("events_extracted") and not result.get("failure_reason"):
        return {"skipped": 1}
    failure = result.get("failure_reason")
    episode = result.get("episodes") or {}
    pages = result.get("pages") or {}
    requests = result.get("requests", [])
    # Require a native split diagnostic. A length stop from page generation
    # or promotion alone says nothing about extraction recovery.
    split = any(
        warning.startswith("output length limit: split ")
        for stage in (result, episode)
        for warning in stage.get("warnings", [])
    )
    raised = any(
        warning.startswith("output length limit: budget ")
        for stage in (result, episode)
        for warning in stage.get("warnings", [])
    )
    exhausted = "reasoning_exhausted" in (failure, episode.get("failure_reason"))
    length = (
        exhausted
        or split
        or raised
        or any(r["finish_reason"] == "length" for r in requests)
    )
    parse = any("parse failed" in w for w in result.get("warnings", []))
    return {
        "attempted": 1,
        "failed": int(bool(failure)),
        "truncated": int(
            length or "length" in (failure, episode.get("failure_reason"))
        ),
        "reasoning_exhausted": int(exhausted),
        "budget_recovered": int(
            raised and not split and not failure and not episode.get("failure_reason")
        ),
        "split_recovered": int(
            split and not failure and not episode.get("failure_reason")
        ),
        "parse_errors": int(
            parse or "parse" in (failure, episode.get("failure_reason"))
        ),
        "episode_failures": int(bool(episode.get("failure_reason"))),
        "page_failures": pages.get("failed", 0),
        "candidates": result.get("candidates", 0),
        "promoted": (result.get("promotion") or {}).get("promoted", 0),
        "conflicts": (result.get("promotion") or {}).get("conflicts", 0),
        "model_calls": len(requests) if requests else result.get("llm_calls", 0),
    }


def summarize(counts: Counter):
    n = counts["attempted"]
    failed = counts["failed"]
    return dict(
        attempted=n,
        skipped=counts["skipped"],
        succeeded=n - failed,
        failed=failed,
        success_rate=(n - failed) / n if n else None,
        failure_rate=failed / n if n else None,
        truncated=counts["truncated"],
        reasoning_exhausted=counts["reasoning_exhausted"],
        budget_recovered=counts["budget_recovered"],
        split_recovered=counts["split_recovered"],
        truncation_rate=counts["truncated"] / n if n else None,
        parse_errors=counts["parse_errors"],
        parse_error_rate=counts["parse_errors"] / n if n else None,
        episode_failures=counts["episode_failures"],
        page_failures=counts["page_failures"],
        candidates=counts["candidates"],
        promoted=counts["promoted"],
        conflicts=counts["conflicts"],
        promotion_rate=counts["promoted"] / counts["candidates"]
        if counts["candidates"]
        else None,
        model_calls=counts["model_calls"],
    )
