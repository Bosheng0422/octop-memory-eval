"""Replay questions against validated, immutable checkpoints."""

import json

from memory_evals.core.files import digest, dump


def recall_again(source, out, k, query_checkpoint):
    info = json.loads((source / "manifest.json").read_text())
    if not info.get("checkpoints"):
        raise ValueError("Replay first with --checkpoints")
    out.mkdir(parents=True, exist_ok=False)
    n = 0
    with (
        (source / "replay.jsonl").open() as rows,
        (out / "replay.jsonl").open("x") as stream,
    ):
        for index, row in enumerate(map(json.loads, rows)):
            if row["questions"]:
                path = source / "checkpoints" / f"{index}.sqlite"
                if digest(path) != row["checkpoint_sha256"]:
                    raise ValueError("Checkpoint hash mismatch")
                questions = [
                    {
                        key: value
                        for key, value in q.items()
                        if key not in {"snippets", "rendered", "latency_ms"}
                    }
                    for q in row["questions"]
                ]
                row["questions"] = query_checkpoint(path, questions, k)
                row.pop("checkpoint_sha256")
            print(json.dumps(row, ensure_ascii=False), file=stream)
            n += 1
    if n != info["sessions"]:
        raise ValueError("Incomplete replay")
    dump(
        out / "manifest.json",
        {
            **info,
            "k": k,
            "checkpoints": False,
            "recalled_from": digest(source / "manifest.json"),
        },
    )
