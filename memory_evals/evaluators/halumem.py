# 读取固定版本的上游提示词，生成模型回答并解析单条裁判结果。

"""Single-question QA using the prompts published by MemTensor/HaluMem.

Source: https://github.com/MemTensor/HaluMem (CC BY-NC-ND 4.0). Point
HALUMEM_REPO at a local clone containing HALUMEM_REVISION. Prompt text is read
from that commit's Git objects and the upstream Python modules are never run.

The reader uses the upstream Mem0 adapter's prompt with the caller's retrieved
context. It calls the model even with empty context so memory-off and empty
retrieval measure the reader's actual behavior. The judge sees the annotated
evidence independently of retrieval. Both calls use the caller's LLMClient
transport and model, one user message, and temperature zero. Callers handle
transport and parsing failures separately from valid judgments.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from memory_evals.core.paths import ROOT

if TYPE_CHECKING:
    from octop_memory.ports.llm import LLMClient

HALUMEM_REVISION = "d653749586bfc7d13f5b68e8851f52155b5b1650"
_DEFAULT_CHECKOUT = ROOT / ".cache" / "HaluMem"
_QA_LABELS = ("Correct", "Hallucination", "Omission")


def _checkout() -> Path:
    return (
        Path(os.environ.get("HALUMEM_REPO") or _DEFAULT_CHECKOUT).expanduser().resolve()
    )


@lru_cache(maxsize=8)
def _read_template(checkout: Path, filename: str, name: str) -> str:
    # 只从固定提交读取指定提示词常量。AST 解析可以直接提取其字符串内容。
    result = subprocess.run(
        [
            "git",
            "-C",
            str(checkout),
            "cat-file",
            "blob",
            f"{HALUMEM_REVISION}:eval/{filename}",
        ],
        capture_output=True,
        encoding="utf-8",
    )
    if result.returncode:
        raise RuntimeError(
            f"Cannot read eval/{filename} at {HALUMEM_REVISION} from {checkout}. "
            "Set HALUMEM_REPO to a HaluMem clone containing that revision."
        )
    for node in ast.parse(result.stdout, filename=filename).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise ValueError(
        f"Expected a prompt string named {name} in upstream eval/{filename}"
    )


def answer_question(client: LLMClient, question: str, context: str) -> str:
    # Reader 的输入是题目和 Octop 的召回文本，哪怕召回为空也会生成回答。
    template = _read_template(_checkout(), "prompts.py", "PROMPT_MEMZERO")
    return client.call_llm(
        template.format(context=context, question=question), temperature=0.0
    )


def _judge(client: LLMClient, prompt: str) -> dict:
    # Ollama's JSON mode returns a bare object. Also recognize the Markdown
    # envelope emitted by the upstream GPT-based runner; the rubric is identical.
    raw = client.call_llm(prompt, temperature=0.0, response_format="json")
    matched = re.search(r"```json\s*(\{.*?\})\s*```", raw, re.DOTALL)
    result = json.loads(matched.group(1) if matched else raw)
    if not isinstance(result, dict):
        raise ValueError("HaluMem judge returned an invalid JSON object")
    return result


def grade_answer(
    client: LLMClient,
    question: str,
    reference: str,
    answer: str,
    evidence: Sequence[str | Mapping[str, str]],
) -> dict:
    """Grade with the original QA rubric and validate the structured label.

    Evidence may be the dataset's sequence of objects or the extracted
    memory_content strings in the same order. Malformed judge output raises
    ValueError so it can be counted as invalid by the caller.
    """
    if isinstance(evidence, str):
        raise TypeError("Pass evidence as a sequence of memory points")
    # Judge 使用数据集参考答案和独立标注的证据来判定模型回答。
    key_memory_points = "\n".join(
        item if isinstance(item, str) else item["memory_content"] for item in evidence
    )
    template = _read_template(
        _checkout(), "eval_tools.py", "EVALUATION_PROMPT_FOR_QUESTION"
    )
    prompt = template.format(
        question=question,
        reference_answer=reference,
        key_memory_points=key_memory_points,
        response=answer,
    )
    judgment = _judge(client, prompt)
    if judgment.get("evaluation_result") not in _QA_LABELS:
        raise ValueError("HaluMem judge returned an unrecognized QA label")
    return {
        "evaluation_result": judgment["evaluation_result"],
        "reasoning": judgment.get("reasoning"),
    }


def grade_memory_point(client: LLMClient, extracted: list[str], expected: str) -> dict:
    """Score coverage of one positive evidence point using the upstream rubric."""
    memories = "\n".join(extracted)
    if not memories.strip():
        # eval/evaluation.py assigns zero without invoking a judge in this case.
        return {"score": 0, "reasoning": None}
    template = _read_template(
        _checkout(), "eval_tools.py", "EVALUATION_PROMPT_FOR_MEMORY_INTEGRITY"
    )
    judgment = _judge(
        client, template.format(memories=memories, expected_memory_point=expected)
    )
    value = judgment.get("score")
    if str(value) not in ("0", "1", "2"):
        raise ValueError("HaluMem integrity judge returned a score outside 0, 1, 2")
    return {"score": int(value), "reasoning": judgment.get("reasoning")}
