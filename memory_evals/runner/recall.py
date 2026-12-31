"""Replay questions against validated, immutable checkpoints."""

import json

from memory_evals.core.files import digest, dump


def recall_again(source, out, k, query_checkpoint):
    from memory_evals.systems.octop.defaults import recall_limit

    info = json.loads((source / "manifest.json").read_text())
    # Checkpoint replay uses automatic prompt recall even if the source was
    # collected in the explicit multi-source search experiment.
    overrides = {
        k: v
        for k, v in info.get("overrides", {}).items()
        if k not in ("k", "recall_mode", "search_corpus")
    }
    if info.get("system", {}).get("name") == "octop":
        info["system"].update(recall_mode="recall", default_k=recall_limit())
        info["system"].pop("search_corpus", None)
    if k is not None:
        overrides["k"] = k
    if not info.get("checkpoints"):
        raise ValueError("Replay first with --checkpoints")
    out.mkdir(parents=True, exist_ok=False)
    n = 0
    with (
        (source / "replay.jsonl").open() as rows,
        (out / "replay.jsonl").open("x") as stream,
    ):
        for index, row in enumerate(map(json.loads, rows)):
            # This derived run contains no restorable session state.
            row.pop("after_sha256", None)
            row.pop("resume_sha256", None)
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
            "k": recall_limit() if k is None else k,
            "overrides": overrides,
            "k_source": "octop-memory" if k is None else "explicit",
            "checkpoints": False,
            "recalled_from": digest(source / "manifest.json"),
        },
    )
