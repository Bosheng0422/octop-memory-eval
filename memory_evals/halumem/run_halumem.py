# 单题演示入口。取第一场的一道题，用临时库跑一次完整流程。

"""Replay the first HaluMem-Medium session and score one held-out QA item."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

from memory_evals.halumem.data import DATA_REV, DATA_SHA, load_case
from memory_evals.providers.ollama import OllamaClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path(".cache/HaluMem-Medium.jsonl")
    )
    parser.add_argument(
        "--question-index", type=int, default=1, help="zero-based within session 0"
    )
    parser.add_argument(
        "--provider", choices=("ollama", "tencent-personal"), default="ollama"
    )
    parser.add_argument("--model", help="Ollama extraction and judge model")
    parser.add_argument("--reader-model", help="Ollama reader model")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    from memory_evals.evaluators.halumem import (
        HALUMEM_REVISION,
        answer_question,
        grade_answer,
        grade_memory_point,
    )
    from memory_evals.systems.octop.defaults import native_defaults
    from memory_evals.systems.octop.single import run_memory

    uuid, dialogue, qa = load_case(args.data, args.question_index)
    if args.provider == "tencent-personal":
        from memory_evals.providers.interactive import InteractiveModelClient

        if args.model or args.reader_model:
            parser.error(
                "Tencent personal mode uses the model selected in the OpenCode profile"
            )
        # The human opens a new chat for every turn. The runner has no cloud credential.
        client = reader = extractor = InteractiveModelClient()
        model_config = {
            "host": "OpenCode interactive",
            "configured_model": "tencent/hy4-flash",
            "response_transport": "operator copy",
            "transcript_directory": str(client.workdir),
        }
        default_report = "halumem-tencent-personal.json"
    else:
        client = OllamaClient(args.model or "qwen3:4b")
        reader = OllamaClient(args.reader_model or "gemma:2b")
        extractor = OllamaClient(client.model, native=True)
        model_config = {
            "extraction_and_judge_model": client.model,
            "reader_model": reader.model,
            "judge_response_format": "json",
            "host": "local Ollama",
            "reader_judge_options": {
                "context_window": 16384,
                "seed": 42,
                "repeat_penalty": 1.1,
                "default_output_limit": 4096,
                "qwen_thinking_requested": False,
            },
        }
        default_report = "halumem-one.json"
    model_config["native_defaults"] = native_defaults()
    report_path = args.report or Path("reports") / default_report
    report = {
        "source": {
            "dataset": "IAAR-Shanghai/HaluMem",
            "file": "HaluMem-Medium.jsonl",
            "revision": DATA_REV,
            "sha256": DATA_SHA,
            "user_uuid": uuid,
            "user_index": 0,
            "session_index": 0,
            "question_index": args.question_index,
        },
        "config": {
            "octop_memory": version("octop-memory"),
            "backend": "sqlite",
            "provider": args.provider,
            **model_config,
            "scorer_revision": HALUMEM_REVISION,
        },
        "question": qa["question"],
        "reference": qa["answer"],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)

    def save(status):
        # 每个阶段写入可独立打开的报告，失败时保留已完成的阶段结果。
        report.update(
            status=status,
            model_calls=client.calls
            + (0 if reader is client else reader.calls + extractor.calls),
            incomplete_model_responses=client.incomplete_responses
            + (
                0
                if reader is client
                else reader.incomplete_responses + extractor.incomplete_responses
            ),
        )
        with NamedTemporaryFile(
            mode="w", dir=report_path.parent, delete=False, encoding="utf-8"
        ) as tmp:
            json.dump(report, tmp, ensure_ascii=False, indent=2)
            tmp.write("\n")
        Path(tmp.name).replace(report_path)

    save("writing")
    try:
        print(
            f"Writing {len(dialogue)} messages and recalling for: {qa['question']}",
            flush=True,
        )
        # 单题适配器完成捕获、提炼和召回，返回可查看的内存轨迹。
        memory = run_memory(dialogue, qa["question"], extractor)
        report["memory"] = memory
        save("answering")
        print(
            f"Answering from {len(memory['snippets'])} retrieved snippets", flush=True
        )
        report["answer"] = answer_question(reader, qa["question"], memory["context"])
        save("grading")
        print("Grading the answer and its evidence", flush=True)
        report["qa_grade"] = grade_answer(
            client, qa["question"], qa["answer"], report["answer"], qa["evidence"]
        )
        assertions = [atom["assertion"] for atom in memory["atoms"]]
        report["evidence_point_grades"] = [
            {
                "expected": point["memory_content"],
                **grade_memory_point(client, assertions, point["memory_content"]),
            }
            for point in qa["evidence"]
        ]
    except (Exception, KeyboardInterrupt) as exc:
        report["failed_stage"] = report["status"]
        report["error"] = str(exc) or type(exc).__name__
        save("error")
        raise
    save("complete")
    print(
        json.dumps(
            {
                "answer": report["answer"],
                "grade": report["qa_grade"],
                "point_grades": report["evidence_point_grades"],
                "report": str(report_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
