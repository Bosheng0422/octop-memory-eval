# 交互模型适配，用成对文件交接提示和回复，由操作者通过终端确认。

"""Hand each LLM prompt to a person using a fresh, interactive OpenCode chat."""

import json
import re
import sys
from pathlib import Path
from tempfile import mkdtemp
from typing import Literal

from octop_memory.ports.llm import LLMTier


class ManualSessionError(Exception):
    """Stop the eval when the operator cancels or cannot interact."""


def _invalid_constant(value: str):
    raise ValueError(f"{value} 不是有效的 JSON 数值")


def _read_answer(path: Path, response_format: str) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("回复文件为空")
    if response_format == "json":
        fence = re.fullmatch(
            r"```(?:json)?[^\S\n]*\n(.*?)\n```", text, re.DOTALL | re.IGNORECASE
        )
        if fence:
            text = fence.group(1).strip()
        content = json.loads(text, parse_constant=_invalid_constant)
        if not isinstance(content, dict) or not content:
            raise ValueError("本次调用需要一个含字段的 JSON 对象")
    return text


class InteractiveModelClient:
    def __init__(self, *, work_root: Path = Path("reports/manual-sessions")):
        if not sys.stdin.isatty():
            raise ManualSessionError(
                "手动评测需要在交互式终端中运行，以便逐条确认模型回复。"
            )
        work_root = Path(work_root).resolve()
        work_root.mkdir(parents=True, exist_ok=True)
        self.workdir = Path(mkdtemp(prefix="run-", dir=work_root))
        self.calls = 0
        self.incomplete_responses = 0

    def call_llm(
        self,
        prompt: str,
        *,
        tier: LLMTier = "light",
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: Literal["text", "json"] = "text",
    ) -> str:
        self.calls += 1
        # 同一编号的两个文件分别保存本次输入和回复。等待操作者确认后读取回复。
        stem = f"{self.calls:03d}"
        prompt_path = self.workdir / f"{stem}-prompt.txt"
        answer_path = self.workdir / f"{stem}-response.txt"
        body = f"[System]\n{system}\n\n[User]\n{prompt}" if system else prompt
        prompt_path.write_text(body, encoding="utf-8")
        answer_path.touch(exist_ok=False)
        print(
            f"\n第 {self.calls} 次模型调用（{tier}，{response_format}）。\n"
            "请新建一个 OpenCode 对话并关闭工具。在本地编辑器打开以下提示文件，"
            "手动复制全部文本到新对话并发送。\n"
            f"{prompt_path}\n"
            "将模型的可见回复原样复制到本地编辑器，保存到以下文件。\n"
            f"{answer_path}",
            flush=True,
        )
        while True:
            try:
                command = (
                    input("保存后按 Enter 读取本次回复，或输入 q 取消：")
                    .strip()
                    .lower()
                )
            except (EOFError, KeyboardInterrupt):
                raise ManualSessionError("手动评测已取消。") from None
            if command in {"q", "quit", "cancel"}:
                raise ManualSessionError("手动评测已取消。")
            if command:
                continue
            try:
                return _read_answer(answer_path, response_format)
            except (OSError, ValueError) as exc:
                self.incomplete_responses += 1
                print(
                    f"未读到有效回复（{exc}）。请检查本次模型输出和回复文件后重新提交。",
                    flush=True,
                )
