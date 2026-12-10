# 固定 HaluMem 语料版本与校验值，读取第一场样例并标准化消息。

"""Load the pinned first HaluMem-Medium session without model dependencies."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

DATA_REV = "cb04336aa1b732d4b24f5186c552456b4099806e"
DATA_SHA = "486fbc130a5c8781a2af27ffa508a1d7855245137aa449c193ac4d29c45634e7"


def load_session(path: Path, question_index: int):
    # 文件通过版本校验后，只读首位用户的首场会话，并从中选取一道题。
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DATA_SHA:
            raise ValueError(
                "Expected the pinned official HaluMem-Medium.jsonl (SHA-256 mismatch)"
            )
        stream.seek(0)
        user = json.loads(stream.readline())
    session = user["sessions"][0]
    if question_index < 0 or question_index >= len(session["questions"]):
        raise ValueError("Question index outside the first session")
    return user["uuid"], session["dialogue"], session["questions"][question_index]


def load_case(path: Path, question_index: int):
    # 单题演示为每条原话分配稳定的 ID，并把无时区的语料时间按 UTC 处理。
    uuid, messages, question = load_session(path, question_index)
    session_id = f"{uuid}/s0"
    dialogue = []
    for index, message in enumerate(messages):
        stamp = datetime.strptime(message["timestamp"], "%b %d, %Y, %H:%M:%S")
        dialogue.append(
            {
                "id": f"s0-m{index:02d}",
                "session_id": session_id,
                "timestamp": stamp.replace(tzinfo=timezone.utc).isoformat(),
                "role": message["role"],
                "content": message["content"],
            }
        )
    return uuid, dialogue, question
