"""PersonaMem V1 discriminative QA. Reference data never enters the reader prompt."""

import ast
import json
import re

from memory_evals.core.paths import ROOT
from memory_evals.datasets.common import csv_rows, lines
from memory_evals.datasets.personamem import basic_profile

PROTOCOL = "personamem-v1-mcq-1"
INSTRUCTION = (
    "Find the most appropriate model response and give your final answer "
    "(a), (b), (c), or (d) after the special token <final_answer>."
)


def _options(text):
    text = text.lower()
    return set(re.findall(r"\(([a-d])\)", text) or re.findall(r"\b([a-d])\b", text))


def parse_choice(response):
    """Match the official inference.py extract_answer, including its fallback."""
    final = response.rsplit("<final_answer>", 1)[-1].strip()
    final = final.removesuffix("</final_answer>").strip()
    for text in (final, response):
        letters = _options(text)
        if len(letters) == 1:
            return f"({letters.pop()})"
    return None


def _legacy_index(folder):
    """Load only evaluation metadata from the old split, never the full persona."""
    csv = folder / "questions_32k.csv"
    histories = folder / "shared_contexts_32k.jsonl"
    if not csv.is_file():
        return {}
    profiles = {}
    if histories.is_file():
        for block in lines(histories):
            for sid, messages in block.items():
                if messages and messages[0]["role"] == "system":
                    profiles[sid] = basic_profile(messages[:1])
    return {
        row["question_id"]: (
            row["user_question_or_message"],
            ast.literal_eval(row["all_options"]),
            row["correct_answer"],
            profiles.get(row["shared_context_id"], {}),
        )
        for row in csv_rows(csv)
    }


class PersonaMemReader:
    def __init__(self, client, raw_dir=None):
        self.client = client
        self.raw_dir = raw_dir or ROOT / "datasets/raw/data/PersonaMem-v1"
        self.legacy = None

    def metadata(self, q):
        options = q.get("options", [])
        if len(options) != 4 or [s[:3] for s in options] != [
            "(a)",
            "(b)",
            "(c)",
            "(d)",
        ]:
            raise ValueError(f"Expected four labeled options for {q['id']}")
        label = q.get("correct_answer")
        profile = q.get("basic_profile", {})
        if not label:
            if self.legacy is None:
                self.legacy = _legacy_index(self.raw_dir)
            if q["id"] in self.legacy:
                question, choices, label, profile = self.legacy[q["id"]]
                if question != q["question"] or choices != options:
                    raise ValueError(f"PersonaMem source mismatch for {q['id']}")
        matches = [s[:3] for s in options if s[3:].strip() == q["answer"]]
        if not label and len(matches) == 1:
            label = matches[0]
        if not label or label not in matches:
            raise ValueError(
                f"Missing or inconsistent PersonaMem label for {q['id']}. "
                "Provide the matching questions_32k.csv via --personamem-raw."
            )
        return label, profile

    def validate_replay(self, path, info, saved):
        """Fail before any paid calls if a legacy label or saved score is missing."""
        keys = set()
        sessions = 0
        with path.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                sessions += 1
                for q in row["questions"]:
                    self.metadata(q)
                    key = (row["user"], row["trace"]["session_id"], q["id"])
                    if key in keys:
                        raise ValueError("Duplicate PersonaMem question")
                    keys.add(key)
        if (
            not keys
            or sessions != info["sessions"]
            or len(keys) != info.get("workload", {}).get("queries", len(keys))
            or (saved is not None and keys != saved.keys())
        ):
            raise ValueError("Incomplete replay or mismatched PersonaMem scores")

    def __call__(self, q, memory):
        from octop_memory.ports.llm import LLMClientError

        label, profile = self.metadata(q)
        sections = []
        if profile:
            sections.append(
                "User demographics: " + json.dumps(profile, ensure_ascii=False)
            )
        if memory.strip():
            sections.append(memory)
        sections.extend((q["question"], INSTRUCTION, repr(q["options"])))
        # A model exhausting its output budget is an unanswered question.
        # Transport or credential failures must not turn into wrong answers.
        response = ""
        try:
            response = self.client.call_llm(
                "\n\n".join(sections), response_format="text"
            )
        except LLMClientError:
            if getattr(self.client, "last_finish_reason", None) != "length":
                raise
        truncated = getattr(self.client, "last_finish_reason", None) == "length"
        predicted = None if truncated else parse_choice(response)
        return dict(
            model_response=response,
            **({"error": "回答达到输出上限，计为未解析"} if truncated else {}),
            predicted_answer=predicted,
            correct_answer=label,
            correct=predicted == label,
            basic_profile=profile,
        )
