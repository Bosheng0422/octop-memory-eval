# 在终端查看单题涉及的原始对话、问题及评测标注。

"""Print the first HaluMem-Medium session and one held-out question as Markdown."""

import argparse
from pathlib import Path

from memory_evals.halumem.data import load_session
from memory_evals.halumem.store import DEFAULT_DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
    )
    parser.add_argument("--question-index", type=int, default=1, help="zero-based")
    args = parser.parse_args()
    try:
        uuid, messages, qa = load_session(args.data, args.question_index)
    except ValueError as exc:
        parser.error(str(exc))
    print("# HaluMem-Medium 语料样例\n")
    print(f"用户 `{uuid}`，会话索引 0，题目索引 {args.question_index}。")
    print(
        "数据来自 [IAAR-Shanghai/HaluMem](https://huggingface.co/datasets/IAAR-Shanghai/HaluMem)。"
    )
    print("\n## 写入记忆的会话原文\n")
    for turn in messages:
        print(f"### {turn['timestamp']} · {turn['role']}\n")
        print(turn["content"], end="\n\n")
    print("## 会话结束后提给助手的问题\n")
    print(qa["question"])
    print("\n## 供评分使用的标注\n")
    print("**参考答案**\n")
    print(qa["answer"])
    print("\n**证据点**\n")
    for point in qa["evidence"]:
        print(f"- {point['memory_content']}")
    if not qa["evidence"]:
        print("数据集标注的证据列表为空。")


if __name__ == "__main__":
    main()
