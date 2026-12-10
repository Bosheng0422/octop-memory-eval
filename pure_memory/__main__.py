"""Prepare benchmark inputs, replay the memory component and grade saved traces."""

import argparse
import json
from pathlib import Path

from datasets.catalog import PROFILES
from datasets.check import check
from datasets.prepare import prepare
from evaluators.scoring import score
from providers.clients import client
from runner.replay import recall, replay
from runner.report import compare, inventory
from runner.snapshot import recall_again


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "list", help="List dataset scopes, evidence types and prerequisites"
    )
    check_cmd = commands.add_parser(
        "check", help="Scan selected source splits without calling models"
    )
    check_cmd.add_argument("--root", type=Path, required=True)
    prep = commands.add_parser(
        "prepare",
        help="Validate and export isolated benchmark units without calling models",
    )
    prep.add_argument("dataset", nargs="?", choices=["all", *PROFILES], default="all")
    prep.add_argument("--root", type=Path, required=True)
    count = prep.add_mutually_exclusive_group()
    count.add_argument("--limit", type=positive, default=1)
    count.add_argument(
        "--full",
        action="store_true",
        help="All units of the selected subset; may require substantial space",
    )
    run = commands.add_parser(
        "run", help="Replay and score cases, or a raw HaluMem/LoCoMo prefix"
    )
    run.add_argument("dataset", choices=list(PROFILES))
    run.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Prepared dataset directory or original HaluMem/LoCoMo file",
    )
    run.add_argument("--extractor", default="qwen3:4b")
    run.add_argument(
        "--extractor-provider", choices=["ollama", "openai-compat"], default="ollama"
    )
    run.add_argument("--constrain-ids", action="store_true")
    run.add_argument("--users", type=positive)
    run.add_argument(
        "--sessions",
        type=positive,
        help="Only for raw files; prepared inputs preserve their cutoffs",
    )
    run.add_argument(
        "--checkpoints",
        action="store_true",
        help="Save SQLite backups before each question group",
    )
    run.add_argument("--replay-only", action="store_true")
    again = commands.add_parser(
        "recall", help="Query immutable checkpoints, no extraction"
    )
    again.add_argument("--source", type=Path, required=True)
    for sub in (run, again):
        sub.add_argument("--k", type=positive, default=5)
    rescore = commands.add_parser("score", help="Grade an existing replay")
    for sub in (run, rescore):
        sub.add_argument("--judge", default="qwen3:4b")
        sub.add_argument(
            "--judge-provider", choices=["ollama", "openai-compat"], default="ollama"
        )
        sub.add_argument(
            "--offline-score",
            action="store_true",
            help="Only provenance metrics, skip semantic support",
        )
    report = commands.add_parser("report")
    report.add_argument("runs", type=Path, nargs="+")
    for sub in (check_cmd, prep, run, again, rescore, report):
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "list":
        for name, profile in PROFILES.items():
            print(
                name,
                profile.mode,
                profile.subset,
                profile.boundary,
                profile.note,
                sep=" | ",
            )
        return
    if args.command == "check":
        return check(args.root, args.out)
    if args.command == "prepare":
        index = prepare(
            args.root,
            args.out,
            PROFILES if args.dataset == "all" else [args.dataset],
            None if args.full else args.limit,
        )
        inventory(index, args.out / "index.html")
        return
    if args.command == "report":
        return compare(args.runs, args.out)
    if args.command == "recall":
        return recall_again(args.source, args.out, args.k, recall)
    if args.command == "run":
        profile = PROFILES[args.dataset]
        if profile.mode == "task":
            parser.error(profile.note)
        if (
            args.offline_score
            and not args.replay_only
            and profile.mode in {"fact", "context"}
        ):
            parser.error(
                "This dataset requires semantic judging. Choose --replay-only to postpone scoring."
            )
        llm = client(
            "extractor",
            args.extractor_provider,
            args.extractor,
            constrain=args.constrain_ids,
        )
        prepared = args.data.is_dir()
        replay(
            args.dataset,
            args.data,
            args.out,
            llm,
            limit_users=args.users if prepared else args.users or 1,
            limit_sessions=args.sessions if prepared else args.sessions or 1,
            k=args.k,
            checkpoints=args.checkpoints,
        )
        if args.replay_only:
            return
    print(
        json.dumps(
            score(
                args.out, args.judge, args.judge_provider, offline=args.offline_score
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
