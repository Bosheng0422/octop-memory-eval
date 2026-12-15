"""Message validation shared by dataset preparation and system adapters."""

from datetime import UTC, datetime


def normalize_dialogue(dialogue: list[dict]) -> list[tuple[str, dict]]:
    """Validate message IDs, roles and text, and normalize times to UTC."""
    history = []
    seen_ids = set()
    for index, turn in enumerate(dialogue, 1):
        role = turn["role"]
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported role at turn {index}: {role!r}")
        content = turn["content"]
        if not isinstance(content, str):
            raise ValueError(f"Expected text content at turn {index}")
        event_id = str(turn.get("id", f"turn-{index}"))
        if not event_id or event_id in seen_ids:
            raise ValueError(
                f"Empty or duplicate turn id at turn {index}: {event_id!r}"
            )
        seen_ids.add(event_id)
        event = {"id": event_id, "role": role, "content": content}
        stamp = turn.get("timestamp", turn.get("timestamp_iso"))
        if stamp is not None:
            value = datetime.fromisoformat(stamp)
            if value.tzinfo is None:
                value = value.replace(tzinfo=UTC)
            event["timestamp_iso"] = value.astimezone(UTC).isoformat()
        history.append((str(turn.get("session_id", "history")), event))
    return history


def normalize_session(session_id: str, dialogue: list[dict]) -> list[dict]:
    # 保留原话和角色，补齐稳定的事件 ID，统一时间格式再检查顺序。
    turns = []
    for index, source in enumerate(dialogue):
        if source.get("session_id", session_id) != session_id:
            raise ValueError("Dialogue includes a message from another session")
        turn = dict(source)
        turn.setdefault("id", f"{session_id}-m{index:02d}")
        turn["session_id"] = session_id
        # Native HaluMem supplies English month names and no timezone. The
        # shared adapter also accepts already-normalized ISO timestamps.
        stamp = turn.get("timestamp")
        if isinstance(stamp, str) and "," in stamp:
            turn["timestamp"] = datetime.strptime(
                stamp, "%b %d, %Y, %H:%M:%S"
            ).isoformat()
        turns.append(turn)
    events = [event for _, event in normalize_dialogue(turns)]
    stamps = [
        datetime.fromisoformat(e["timestamp_iso"])
        for e in events
        if "timestamp_iso" in e
    ]
    if stamps != sorted(stamps):
        raise ValueError(
            f"Dialogue turns are out of chronological order in {session_id}"
        )
    return events
