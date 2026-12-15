# 将数据集标注传给各项 HaluMem 裁判，并汇总逐题、逐记忆点指标。

"""Post-checkpoint scoring for the HaluMem adapter.

Use genuine reader predictions and immutable retrieval snapshots from the
session being scored. All reference data stays on this side of the boundary.
Semantic metrics follow the formulas in MemTensor/HaluMem's eval/evaluation.py
at grading.HALUMEM_REVISION. Undefined ratios are represented as JSON null.
Lexical diagnostics have separate names and never generate semantic labels.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable

from memory_evals.evaluators.halumem import (
    _checkout,
    _judge,
    _read_template,
    grade_answer,
    grade_memory_point,
)

QA_LABELS = ("Correct", "Hallucination", "Omission")
UPDATE_LABELS = (*QA_LABELS, "Other")
RECORD_KEYS = (
    "memory_integrity_records",
    "memory_accuracy_records",
    "memory_update_records",
    "question_answering_records",
)


def qa_diagnostics(reference: str, answer: str) -> dict:
    """Compare NFC/casefold/whitespace-normalized text; keep signs and numbers.

    F1 is multiset overlap on Unicode words and individual punctuation marks.
    It does not detect entailment, paraphrases or appropriate abstentions.
    """

    def normalize(text):
        return " ".join(unicodedata.normalize("NFC", text).casefold().split())

    gold = normalize(reference)
    pred = normalize(answer)
    left = Counter(re.findall(r"\w+|[^\w\s]", gold))
    right = Counter(re.findall(r"\w+|[^\w\s]", pred))
    total = left.total() + right.total()
    return {
        "normalized_exact_match": gold == pred,
        "token_f1": 2 * (left & right).total() / total if total else 1.0,
    }


def grade_question(client, qa: dict, answer: str) -> dict:
    # 统一批量流程的 QA 输入，再交给单题裁判。
    return grade_answer(client, qa["question"], qa["answer"], answer, qa["evidence"])


def _grade_update(client, retrieved, point):
    template = _read_template(
        _checkout(), "eval_tools.py", "EVALUATION_PROMPT_FOR_UPDATE_MEMORY"
    )
    result = _judge(
        client,
        template.format(
            memories="\n".join(retrieved),
            updated_memory=point["memory_content"],
            original_memory="\n".join(point["original_memories"]),
        ),
    )
    if result.get("evaluation_result") not in UPDATE_LABELS:
        raise ValueError("Unknown HaluMem update label")
    return {
        "memory_update_type": result["evaluation_result"],
        "reasoning": result.get("reason"),
    }


def _grade_accuracy(client, dialogue, gold, assertion):
    template = _read_template(
        _checkout(), "eval_tools.py", "EVALUATION_PROMPT_FOR_MEMORY_ACCURACY"
    )
    result = _judge(
        client,
        template.format(
            dialogue=dialogue, golden_memories=gold, candidate_memory=assertion
        ),
    )
    score = str(result.get("accuracy_score"))
    if score not in ("0", "1", "2"):
        raise ValueError("Invalid HaluMem extraction accuracy score")
    included = str(result.get("is_included_in_golden_memories", "false")).lower()
    if included not in ("true", "false"):
        raise ValueError("Invalid HaluMem inclusion flag")
    return {
        "memory_accuracy_score": int(score),
        "is_included_in_golden_memories": included,
        "reasoning": result.get("reason"),
    }


def grade_session(
    client,
    session: dict,
    extracted: list[str],
    answers: list[str],
    update_contexts: dict[int, list[str]],
    *,
    saved_qa_grades: list[dict] | None = None,
) -> dict:
    """Apply the four upstream semantic rubrics to one checkpoint.

    extracted contains all assertions created by this session. answers follows
    the session's question order. Each eligible update (is_update "True" with
    original_memories) needs an explicit result in update_contexts, indexed
    by position in memory_points. [] denotes a real query returning no hits.
    As in the upstream runner, those empty-result updates enter integrity.
    A malformed judge output counts as invalid; a transport failure propagates
    so the caller can retry the checkpoint. If saved_qa_grades is supplied,
    reuse its label/reasoning fields in question order without another QA call.
    """
    # 对这一场分别记录记忆覆盖、更新、准确性与问答判定。
    records = {key: [] for key in RECORD_KEYS}
    if session.get("is_generated_qa_session", False):
        return records
    questions = session.get("questions", [])
    points = session["memory_points"]
    if len(answers) != len(questions):
        raise ValueError("Expected one reader prediction per question")
    if saved_qa_grades is not None and len(saved_qa_grades) != len(questions):
        raise ValueError("Expected one saved QA judgment per question")
    for index, point in enumerate(points):
        if (
            point["is_update"] == "True"
            and point["original_memories"]
            and index not in update_contexts
        ):
            raise ValueError(
                f"Missing checkpoint update retrieval for memory_points[{index}]"
            )
    for index, point in enumerate(points):
        record = {**point, "point_index": index}
        retrieved = update_contexts.get(index, [])
        if point["is_update"] == "True" and retrieved:
            record["memories_from_system"] = retrieved
            try:
                record.update(_grade_update(client, retrieved, point))
            except ValueError as exc:
                record.update(memory_update_type=None, judge_error=str(exc))
            records["memory_update_records"].append(record)
        else:
            try:
                result = grade_memory_point(client, extracted, point["memory_content"])
                record.update(
                    memory_integrity_score=result["score"],
                    reasoning=result["reasoning"],
                )
            except ValueError as exc:
                record.update(memory_integrity_score=None, judge_error=str(exc))
            records["memory_integrity_records"].append(record)

    lines = []
    for turn in session["dialogue"]:
        lines.append(f"[{turn['timestamp']}]{turn['role']}: {turn['content']}")
        if turn["role"] == "assistant":
            lines.append("")
    dialogue = "\n".join(lines)
    gold = "\n".join(
        p["memory_content"] for p in points if p["memory_source"] != "interference"
    )
    for index, assertion in enumerate(extracted):
        record = {"extraction_index": index, "memory_content": assertion}
        try:
            record.update(_grade_accuracy(client, dialogue, gold, assertion))
        except ValueError as exc:
            record.update(
                memory_accuracy_score=None,
                is_included_in_golden_memories="false",
                judge_error=str(exc),
            )
        records["memory_accuracy_records"].append(record)
    for index, (question, answer) in enumerate(zip(questions, answers, strict=True)):
        if saved_qa_grades is not None:
            grade = saved_qa_grades[index]
            label = grade["label"]
            records["question_answering_records"].append(
                {
                    "question_index": index,
                    "result_type": label if label in QA_LABELS else None,
                    "reasoning": grade.get("reasoning"),
                }
            )
            continue
        record = {**question, "question_index": index, "system_response": answer}
        try:
            result = grade_question(client, question, answer)
            record.update(
                result_type=result["evaluation_result"], reasoning=result["reasoning"]
            )
        except ValueError as exc:
            record.update(result_type=None, judge_error=str(exc))
        records["question_answering_records"].append(record)
    return records


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _label_rates(records, field, labels, stem):
    counts = Counter(r[field] for r in records)
    total = len(records)
    valid = sum(counts[label] for label in labels)
    result = {f"{stem}_num": total, f"{stem}_valid_num": valid}
    for label in labels:
        metric = f"{label.lower()}_{stem}_ratio"
        result[f"{metric}(all)"] = _ratio(counts[label], total)
        result[f"{metric}(valid)"] = _ratio(counts[label], valid)
    return result


def aggregate_grades(session_records: Iterable[dict]) -> dict:
    """Micro-average raw scores across selected checkpoints; empty strata are null."""
    records = {key: [] for key in RECORD_KEYS}
    for session in session_records:
        for key in RECORD_KEYS:
            records[key].extend(session[key])
    integrity = records["memory_integrity_records"]
    accuracy = records["memory_accuracy_records"]
    updates = records["memory_update_records"]
    questions = records["question_answering_records"]
    positive = [r for r in integrity if r["memory_source"] != "interference"]
    interference = [r for r in integrity if r["memory_source"] == "interference"]
    valid = [r for r in positive if r["memory_integrity_score"] is not None]
    full = sum(r["memory_integrity_score"] == 2 for r in valid)
    weighted = sum(r["importance"] * r["memory_integrity_score"] / 2 for r in valid)
    weight = sum(r["importance"] for r in positive)
    valid_weight = sum(r["importance"] for r in valid)
    recalled = _ratio(full, len(positive))
    memory_integrity = {
        "recall(all)": recalled,
        "recall(valid)": _ratio(full, len(valid)),
        "weighted_recall(all)": _ratio(weighted, weight),
        "weighted_recall(valid)": _ratio(weighted, valid_weight),
        "memory_valid_importance_sum": valid_weight,
        "memory_importance_sum": weight,
        "memory_valid_num": len(valid),
        "memory_num": len(positive),
    }
    rejected = sum(r["memory_integrity_score"] == 0 for r in interference)
    judged_interference = sum(
        r["memory_integrity_score"] is not None for r in interference
    )
    memory_accuracy = {
        "interference_accuracy(all)": _ratio(rejected, len(interference)),
        "interference_accuracy(valid)": _ratio(rejected, judged_interference),
        "interference_memory_valid_num": judged_interference,
        "interference_memory_num": len(interference),
    }
    target = [
        r for r in accuracy if r["is_included_in_golden_memories"] in ("true", "True")
    ]
    for group, metric, count in (
        (target, "target_accuracy", "target_memory"),
        (accuracy, "weighted_accuracy", "memory"),
    ):
        scores = [
            r["memory_accuracy_score"]
            for r in group
            if r["memory_accuracy_score"] is not None
        ]
        value = sum(scores) / 2
        memory_accuracy.update(
            {
                f"{metric}(all)": _ratio(value, len(group)),
                f"{metric}(valid)": _ratio(value, len(scores)),
                f"{count}_valid_num": len(scores),
                f"{count}_num": len(group),
            }
        )
    precision = memory_accuracy["target_accuracy(all)"]
    f1 = None
    if precision is not None and recalled is not None:
        f1 = (
            2 * precision * recalled / (precision + recalled)
            if precision + recalled
            else 0.0
        )

    by_type = {}
    for kind in ("Event Memory", "Persona Memory", "Relationship Memory"):
        extracted = [r for r in integrity if r["memory_type"] == kind]
        updated = [r for r in updates if r["memory_type"] == kind]
        covered = sum(r["memory_integrity_score"] == 2 for r in extracted)
        changed = sum(r["memory_update_type"] == "Correct" for r in updated)
        total = len(extracted) + len(updated)
        by_type[kind] = {
            "memory_integrity_acc": _ratio(covered, total),
            "memory_update_acc": _ratio(changed, total),
            "total_num": total,
            "memory_acc": _ratio(covered + changed, total),
        }
    return {
        "memory_integrity": memory_integrity,
        "memory_accuracy": memory_accuracy,
        "memory_extraction_f1": f1,
        "memory_update": _label_rates(
            updates, "memory_update_type", UPDATE_LABELS, "update_memory"
        ),
        "question_answering": _label_rates(questions, "result_type", QA_LABELS, "qa"),
        "memory_type_accuracy": by_type,
    }
