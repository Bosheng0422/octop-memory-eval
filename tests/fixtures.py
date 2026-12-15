"""Shared, offline HaluMem fixtures with controlled extraction outputs."""

import json


def session(day, fact, questions=()):
    stamp = f"Sep {day:02}, 2025, 18:00:00"
    source = {
        "start_time": stamp,
        "end_time": stamp,
        "dialogue": [{"role": "user", "timestamp": stamp, "content": fact}],
        "memory_points": [],
    }
    if questions:
        source["questions"] = [
            {
                "question": q,
                "answer": a,
                "question_type": "Fact Recall",
                "evidence": [{"memory_content": a}],
            }
            for q, a in questions
        ]
    return source


def scripted_extraction(prompt, *, seen, **_):
    marker = "INPUT (raw events to extract from):"
    if marker not in prompt:
        return '{"episodes":[]}'
    events, _ = json.JSONDecoder().raw_decode(prompt.rsplit(marker, 1)[1].lstrip())
    (event,) = events
    if (
        "session_id" not in event
    ):  # Episode extractor serializes a different input shape.
        return '{"episodes":[]}'
    subject, *_, label = event["content"].split()
    seen.append(event["session_id"])
    return json.dumps(
        {
            "candidates": [
                {
                    "candidate_type": "Decision",
                    "title": f"{subject} label",
                    "assertion": event["content"],
                    "verbatim_quote": event["content"],
                    "quote_event_id": event["event_id"],
                    "subject": {"name": subject, "entity_type": "Project"},
                    "source_refs": [event["event_id"]],
                    "confidence": "high",
                    "importance": "high",
                    "recommended_action": "promote",
                    "promotion_reason": f"Chosen label {label}",
                }
            ]
        }
    )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint(atoms, snippets, rendered):
    return dict(
        user="test",
        excluded={},
        points=[],
        trace=dict(
            session_id="s0",
            raw=dict(ids=["D1:1", "D1:2"], count=2, submitted=2),
            candidates=[dict(raw_event_ids=["D1:1"])],
            atoms=atoms,
            active_atom_count=sum(not a["deprecated"] for a in atoms),
            decisions=[],
            extraction={"warnings": []},
        ),
        questions=[
            dict(
                id="q1",
                kind=1,
                latency_ms=0,
                evidence=["D1:1", "D1:2"],
                rendered=rendered,
                snippets=snippets,
            )
        ],
    )
