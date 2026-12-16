# 批量评测入口。按用户和会话重放语料，在每个会话边界提炼、召回、作答并保存结果。

"""Replay pinned HaluMem users in publication order, with a durable question cutoff."""

import argparse
import fcntl
import json
import os
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from getpass import getpass
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen

from memory_evals.core.paths import ROOT
from memory_evals.evaluators.halumem import HALUMEM_REVISION, answer_question
from memory_evals.halumem.data import DATA_REV, DATA_SHA
from memory_evals.halumem.grading import grade_question, qa_diagnostics
from memory_evals.halumem.store import (
    DEFAULT_DATA,
    base_session,
    load_users,
    metrics,
    save,
    session_path,
    summarize,
)
from memory_evals.halumem.summarize_medium import write_report
from memory_evals.providers.ollama import OllamaClient
from memory_evals.systems.octop.defaults import extraction_budget, native_defaults
from memory_evals.systems.octop.ingest import UserMemory


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def run_lock(folder):
    # 同一个运行目录同时只允许一个写入者。面板仍可读取已发布的文件。
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".writer.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another runner is writing to this report") from exc
        yield


def config_for(args, selected):
    # 配置指纹用于续跑。语料、模型或用户选择发生变化时，需要一个不同的运行目录。
    shared = {
        "data_sha256": DATA_SHA,
        "data_revision": DATA_REV,
        "rubric_revision": HALUMEM_REVISION,
        "extraction_budget": extraction_budget(),
        "native_defaults": native_defaults(),
        "octop_memory_version": version("octop-memory"),
        "user_indices": selected,
        "schema_version": 1,
    }
    if args.provider == "tencent-tokenhub":
        from memory_evals.halumem.prepare_tencent import tencent_config

        return tencent_config(shared, args.model)
    with urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as response:
        available = {x["name"]: x["digest"] for x in json.load(response)["models"]}
    models = sorted({args.extractor, args.reader, args.judge})
    missing = set(models) - available.keys()
    if missing:
        raise ValueError(f"Pull the missing local model(s) first: {sorted(missing)}")
    return {
        **shared,
        "extractor": args.extractor,
        "reader": args.reader,
        "judge": args.judge,
        "model_digests": {model: available[model] for model in models},
        "provider": "ollama-local",
    }


def clients_for(args, cfg):
    # 按抽取、作答、裁判三个角色装配客户端。裁判要返回约定的 JSON 标签和理由。
    judge_schema = {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "evaluation_result": {
                "type": "string",
                "enum": ["Correct", "Omission", "Hallucination"],
            },
        },
        "required": ["evaluation_result", "reasoning"],
    }
    if getattr(args, "provider", "ollama-local") == "tencent-tokenhub":
        from memory_evals.providers.tencent import TencentTokenHubClient

        credential_file = getattr(args, "credential_file", None)
        key = (
            credential_file.read_bytes().strip().decode("ascii", errors="replace")
            if credential_file is not None
            else os.environ.get("TOKENHUB_API_KEY")
        )
        if credential_file is None and not key and args.prompt_key:
            key = getpass("腾讯云标准 TokenHub API Key（隐藏输入）: ").strip()
        if not key:
            raise ValueError(
                "Set TOKENHUB_API_KEY, use --credential-file, or run with --prompt-key."
            )
        model = cfg["judge"]
        client = TencentTokenHubClient(model, api_key=key)
        client.preflight()
        return (
            TencentTokenHubClient(model, api_key=key, native=True),
            client,
            TencentTokenHubClient(model, api_key=key, json_schema=judge_schema),
        )
    return (
        OllamaClient(args.extractor, native=True),
        OllamaClient(args.reader),
        OllamaClient(args.judge, json_schema=judge_schema),
    )


def publish(manifest, folder):
    # 会话详情单独落盘，manifest.json 只保存运行级进度和会话摘要。
    manifest["updated_at"] = now()
    manifest["metrics"] = metrics(manifest["users"])
    save(folder / "manifest.json", manifest)


def new_manifest(users, selected, config):
    summaries = []
    for ui in selected:
        user = users[ui]
        sessions = [
            summarize(base_session(user["uuid"], si, s))
            for si, s in enumerate(user["sessions"])
        ]
        summaries.append(
            {
                "index": ui,
                "uuid": user["uuid"],
                "sessions": sessions,
                "session_count": len(sessions),
                "question_count": sum(s["question_count"] for s in sessions),
            }
        )
    return {
        "dataset": "HaluMem-Medium",
        "config": config,
        "started_at": now(),
        "users": summaries,
        "dataset_units": len(users),
    }


def run(args):
    users = load_users(args.data)
    selected = list(range(len(users))) if args.all_users else [args.user_index]
    if any(ui < 0 or ui >= len(users) for ui in selected):
        raise ValueError(f"user index must be between 0 and {len(users) - 1}")
    name = "medium-all" if args.all_users else f"medium-user{args.user_index}"
    if getattr(args, "provider", "ollama-local") == "tencent-tokenhub":
        name += "-tencent"
    folder = args.run_dir or ROOT / "reports" / name
    with run_lock(folder):
        cfg = config_for(args, selected)
        path = folder / "manifest.json"
        if path.exists():
            manifest = json.loads(path.read_text())
            if manifest["config"] != cfg:
                raise ValueError(
                    "Data, model or selection changed. Choose a different --run-dir."
                )
        else:
            manifest = new_manifest(users, selected, cfg)
        extractor, reader, judge = clients_for(args, cfg)
        provider = cfg.get("provider", "ollama-local")
        grade_only = getattr(args, "grade_existing_only", False)
        manifest["status"] = "running"
        manifest.pop("error", None)
        publish(manifest, folder)
        try:
            for user in manifest["users"]:
                # 每个用户一份累积记忆库。所有会话按语料中的顺序逐场写入。
                ui = user["index"]
                db = folder / "users" / str(ui) / "memory.sqlite"
                if (
                    not grade_only
                    and not db.exists()
                    and any(s["atom_count"] is not None for s in user["sessions"])
                ):
                    raise ValueError(
                        f"Missing cumulative memory database for user {ui}: {db}"
                    )
                db.parent.mkdir(parents=True, exist_ok=True)
                with ExitStack() as resources:
                    memory = None
                    for si, source in enumerate(users[ui]["sessions"]):
                        path = session_path(folder, ui, si)
                        doc = (
                            json.loads(path.read_text())
                            if path.exists()
                            else base_session(user["uuid"], si, source)
                        )
                        # 迁移后已完整回放的旧会话保留原记忆、召回和答案，可以直接重评。
                        historical = doc.get("source_status") == "complete"
                        if historical and (
                            doc["memory"] is None
                            or any(q["prediction"] is None for q in doc["questions"])
                        ):
                            raise ValueError(f"Missing source history in {path}")
                        if grade_only and doc["memory"] is None:
                            continue
                        if doc["status"] == "complete":
                            user["sessions"][si] = summarize(doc)
                            continue

                        def checkpoint():
                            # 先保存详细记录，再发布摘要。重启可从最后保存的结果继续。
                            save(path, doc)
                            user["sessions"][si] = summarize(doc)
                            publish(manifest, folder)

                        doc["status"] = "running"
                        checkpoint()
                        sid = doc["session_id"]
                        if memory is None and not historical and not grade_only:
                            memory = resources.enter_context(UserMemory(db, extractor))
                        print(
                            f"User {ui + 1} · session {si + 1}/{len(user['sessions'])} · {len(doc['questions'])} QA",
                            flush=True,
                        )
                        if doc["memory"] is None:
                            # 写入和提炼只接收当前会话的原话。语料标注仍留在评测端。
                            doc["memory"] = memory.ingest(sid, source["dialogue"])
                            doc["memory_provenance"] = {
                                "provider": provider,
                                "model": cfg["extractor"],
                            }
                            checkpoint()
                        for question in doc["questions"]:
                            if question["grade"]:
                                continue
                            if question["prediction"] is None:
                                if grade_only:
                                    continue
                                # 用独立题目线程召回，并核对记忆库停留在当前会话。
                                recalled = memory.recall(
                                    question["question"],
                                    f"{sid}/qa{question['index']}",
                                    expected_session_id=sid,
                                )
                                question.update(recalled)
                                # 作答模型看到题目和真实召回的文本。
                                question["prediction"] = answer_question(
                                    reader, question["question"], recalled["context"]
                                )
                                question["prediction_provenance"] = {
                                    "provider": provider,
                                    "model": cfg["reader"],
                                }
                                checkpoint()
                            # 作答落盘后，才把参考答案和标注证据交给裁判。
                            grade = grade_question(
                                judge, question, question["prediction"]
                            )
                            question["grade"] = {
                                "provider": provider,
                                "model": cfg["judge"],
                                "label": grade["evaluation_result"],
                                "reasoning": grade["reasoning"],
                            }
                            question["lexical"] = qa_diagnostics(
                                question["answer"], question["prediction"]
                            )
                            checkpoint()
                        # Gold-guided update probes run only after this checkpoint's product questions.
                        # The results are used exclusively by the offline operations scorer.
                        if historical:
                            # Its immutable update probes were captured before later sessions were ingested.
                            doc["status"] = "complete"
                            checkpoint()
                            continue
                        if grade_only:
                            # Later use the real original history cutoff for missing predictions/probes.
                            continue
                        for pi, point in enumerate(source["memory_points"]):
                            if (
                                point["is_update"] == "True"
                                and point["original_memories"]
                            ):
                                probe = memory.probe(
                                    point["memory_content"], expected_session_id=sid
                                )
                                doc["update_contexts"][str(pi)] = [
                                    s["text"] for s in probe["snippets"]
                                ]
                        doc["status"] = "complete"
                        checkpoint()
            manifest["status"] = (
                "complete"
                if all(
                    s["status"] == "complete"
                    for u in manifest["users"]
                    for s in u["sessions"]
                )
                else "graded_existing"
            )
        except BaseException as exc:
            manifest.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            publish(manifest, folder)
            write_report(folder, args.data)
        print(json.dumps(manifest["metrics"], ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--user-index",
        type=int,
        default=0,
        help="Zero-based user index (default: first user)",
    )
    group.add_argument("--all-users", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--provider",
        choices=("tencent-tokenhub", "ollama-local"),
        default="tencent-tokenhub",
    )
    parser.add_argument(
        "--model",
        default="hy4-flash",
        help="Tencent TokenHub model for all new inference",
    )
    credentials = parser.add_mutually_exclusive_group()
    credentials.add_argument(
        "--prompt-key",
        action="store_true",
        help="Prompt once, without echo, for a standard TokenHub API key",
    )
    credentials.add_argument(
        "--credential-file",
        type=Path,
        help="Read a standard TokenHub API key from a private file",
    )
    parser.add_argument(
        "--grade-existing-only",
        action="store_true",
        help="Grade saved answers without additional extraction or reading",
    )
    parser.add_argument("--extractor", default="qwen3:4b")
    parser.add_argument("--reader", default="gemma:2b")
    parser.add_argument("--judge", default="qwen3:4b")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
