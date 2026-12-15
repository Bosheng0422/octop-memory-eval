# 根据已完成的会话快照补算逐操作评测，复用已保存的问答判定。

"""Score extraction and updates from completed immutable HaluMem session reports.

Run after (or during) replay. Only sessions already marked complete in the
manifest at invocation are scored. Existing Q&A predictions and judgments are
reused. Source checkpoints are read-only. Per-session scores and aggregate
metrics are published atomically and can be resumed on the next invocation.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from urllib.request import urlopen

from memory_evals.evaluators.halumem import HALUMEM_REVISION
from memory_evals.halumem.grading import aggregate_grades, grade_session
from memory_evals.halumem.store import save, session_path


def _grade_snapshot(client, snapshot):
    # 从快照选出本场新建的正式记忆，并复用当时保存的探针召回及问答判定。
    memory = snapshot["memory"]
    facts = {atom["id"]: atom["assertion"] for atom in memory["atoms"]}
    extracted = [facts[atom_id] for atom_id in memory["atom_changes"]["created"]]
    questions = snapshot["questions"]
    return grade_session(
        client,
        snapshot,
        extracted,
        [q["prediction"] for q in questions],
        {int(idx): items for idx, items in snapshot["update_contexts"].items()},
        saved_qa_grades=[q["grade"] for q in questions],
    )


def _make_judge(model, provider, digest, *, prompt_for_key):
    if provider == "tencent-tokenhub":
        from memory_evals.providers.tencent import TencentTokenHubClient

        key = os.environ.get("TOKENHUB_API_KEY")
        if not key and prompt_for_key and sys.stdin.isatty():
            import getpass
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                key = getpass.getpass("Tencent TokenHub API key: ")
        client = TencentTokenHubClient(model, api_key=key)
        client.preflight()
        return client
    if provider != "ollama-local":
        raise ValueError("Unsupported judge provider in run manifest")
    from memory_evals.providers.ollama import OllamaClient

    if digest:
        with urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as resp:
            digests = {m["name"]: m["digest"] for m in json.load(resp)["models"]}
        if digests.get(model) != digest:
            raise ValueError(f"The local {model} digest differs from the run manifest")
    return OllamaClient(model)


def score_run(run_dir: Path, client=None, *, prompt_for_key=False):
    """Score every completed session in the current manifest snapshot."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    run_config = manifest["config"]
    model = run_config["judge"]
    provider = (
        run_config.get("judge_provider")
        or run_config.get("role_providers", {}).get("judge")
        or run_config.get("provider", "ollama-local")
    )
    config = {
        "judge": model,
        "judge_digest": manifest["config"].get("model_digests", {}).get(model),
        "scorer_revision": HALUMEM_REVISION,
        "format_version": 1,
        "response_format": "json",
        "qa_source": "saved checkpoint judgments",
    }
    if provider != "ollama-local":
        config["judge_provider"] = provider
    all_records = []
    scored = []
    selected = 0
    for user in manifest["users"]:
        user_idx = int(user["index"])
        for session in user["sessions"]:
            selected += 1
            if session["status"] != "complete":
                continue
            session_idx = int(session["index"])
            source = session_path(run_dir, user_idx, session_idx)
            raw = source.read_bytes()
            # 会话文件内容和评分配置都一致时，可以直接复用逐操作结果。
            source_sha = hashlib.sha256(raw).hexdigest()
            path = Path("operation-records") / str(user_idx) / f"{session_idx}.json"
            target = run_dir / path
            cache = (
                json.loads(target.read_text(encoding="utf-8"))
                if target.exists()
                else {}
            )
            if (
                cache.get("source_sha256") != source_sha
                or cache.get("config") != config
            ):
                if client is None:
                    client = _make_judge(
                        model,
                        provider,
                        config["judge_digest"],
                        prompt_for_key=prompt_for_key,
                    )
                records = _grade_snapshot(client, json.loads(raw))
                save(
                    target,
                    {
                        "source": str(source.relative_to(run_dir)),
                        "source_sha256": source_sha,
                        "config": config,
                        "records": records,
                    },
                )
            else:
                records = cache["records"]
            all_records.append(records)
            scored.append(
                {
                    "user_index": user_idx,
                    "session_index": session_idx,
                    "records": str(path),
                }
            )
            print(
                f"Scored operations for user {user_idx}, session {session_idx}",
                flush=True,
            )
    result = {
        "config": config,
        "scored_sessions": len(scored),
        "manifest_sessions": selected,
        "sessions": scored,
        "overall_score": aggregate_grades(all_records),
    }
    save(run_dir / "operations.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    # Serialize CLI writers so a slower run cannot overwrite a newer aggregate.
    import fcntl

    with (args.run_dir / ".score-operations.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summary = score_run(args.run_dir, prompt_for_key=True)
    print(
        f"{summary['scored_sessions']} sessions scored; see {args.run_dir / 'operations.json'}"
    )


if __name__ == "__main__":
    main()
