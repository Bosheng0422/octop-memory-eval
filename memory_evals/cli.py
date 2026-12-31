"""Prepare benchmark inputs, replay memory systems and grade saved traces."""

import argparse
import json
from functools import partial
from pathlib import Path

from memory_evals.core.paths import ROOT
from memory_evals.core.progress import MAX_WORKERS
from memory_evals.datasets.catalog import PROFILES
from memory_evals.datasets.check import check
from memory_evals.datasets.prepare import prepare
from memory_evals.evaluators.ranked import evidence_datasets
from memory_evals.evaluators.scoring import score
from memory_evals.providers.config import (
    PROVIDERS,
    load_model_config,
    resolve_model_spec,
)
from memory_evals.reporting.html import compare, inventory
from memory_evals.runner.recall import recall_again
from memory_evals.runner.replay import replay
from memory_evals.systems.registry import create_system, list_systems


def _make_system(name, spec, recall_mode, max_chars):
    client = None
    if name == "octop":
        from memory_evals.providers.factory import build_client

        client = build_client(spec)
    return create_system(
        name, extractor=client, recall_mode=recall_mode, max_chars=max_chars
    )


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def _role_overrides(args, role):
    data = {
        "model": getattr(args, role, None),
        "provider": getattr(args, f"{role}_provider", None),
        "base_url": getattr(args, f"{role}_base_url", None),
        "api_key_env": getattr(args, f"{role}_api_key_env", None),
        "credential_file": getattr(args, f"{role}_credential_file", None),
    }
    if role == "extractor":
        data["reasoning"] = getattr(args, "extractor_reasoning", None)
        data["model_heavy"] = getattr(args, "extractor_heavy", None)
        if getattr(args, "constrain_ids", False):
            data["constrain_ids"] = True
    return {k: v for k, v in data.items() if v is not None}


def _add_role_args(parser, role, *, with_extractor_opts=False):
    parser.add_argument(f"--{role}", default=None)
    parser.add_argument(f"--{role}-provider", choices=list(PROVIDERS), default=None)
    parser.add_argument(f"--{role}-base-url", default=None)
    parser.add_argument(f"--{role}-api-key-env", default=None)
    parser.add_argument(f"--{role}-credential-file", default=None)
    if with_extractor_opts:
        parser.add_argument("--extractor-heavy", default=None)
        parser.add_argument(
            "--extractor-reasoning",
            help="Override the installed memory library's reasoning preference for this run",
        )
        parser.add_argument("--constrain-ids", action="store_true")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dashboard = commands.add_parser(
        "dashboard", help="Serve the local evaluation dashboard"
    )
    dashboard.add_argument("--port", type=positive, default=8771)
    commands.add_parser(
        "list", help="List dataset scopes, evidence types and prerequisites"
    )
    check_cmd = commands.add_parser(
        "check", help="Scan selected source splits without calling models"
    )
    prep = commands.add_parser(
        "prepare",
        help="Validate and export isolated benchmark units without calling models",
    )
    prep.add_argument("dataset", nargs="?", choices=["all", *PROFILES], default="all")
    for sub in (check_cmd, prep):
        sub.add_argument(
            "--root",
            type=Path,
            default=ROOT / "datasets/raw",
            help="Raw benchmark directory (default: %(default)s)",
        )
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
    run.add_argument("--system", choices=list(list_systems()), default="octop")
    run.add_argument("--recall-mode", choices=["recall", "search"], default="recall")
    run.add_argument("--max-context-chars", type=positive, default=None)
    _add_role_args(run, "extractor", with_extractor_opts=True)
    run.add_argument("--users", type=positive)
    run.add_argument(
        "--sessions",
        type=positive,
        help="Only for raw files; prepared inputs preserve their cutoffs",
    )
    run.add_argument(
        "--checkpoints",
        action="store_true",
        help="Save session boundaries for recovery and pre-question SQLite backups",
    )
    run.add_argument(
        "--resume-from", type=Path, help="Branch an Octop replay with saved checkpoints"
    )
    run.add_argument(
        "--from-session",
        type=positive,
        help="First session to replay again (1-based, across units)",
    )
    run.add_argument("--replay-only", action="store_true")
    again = commands.add_parser(
        "recall", help="Query immutable checkpoints, no extraction"
    )
    again.add_argument("--source", type=Path, required=True)
    for sub in (run, again):
        sub.add_argument(
            "--k",
            type=positive,
            help="Explicit recall limit (default: use the memory system default)",
        )
    rescore = commands.add_parser("score", help="Grade an existing replay")
    rescore.add_argument(
        "--source",
        type=Path,
        help="Copy a PersonaMem V1 replay into a new --out and reuse existing diagnostics",
    )
    for sub in (run, rescore):
        sub.add_argument(
            "--workers",
            type=positive,
            default=1,
            choices=range(1, MAX_WORKERS + 1),
            help="Processes for independent units (default 1). Fact grading stays serial.",
        )
        _add_role_args(sub, "reader")
        sub.add_argument(
            "--personamem-raw",
            type=Path,
            help="Legacy V1 replay metadata directory containing questions_32k.csv and shared_contexts_32k.jsonl",
        )
        sub.add_argument(
            "--mcq-only",
            action="store_true",
            help="PersonaMem V1: answer the questions without an auxiliary judge",
        )
        sub.add_argument(
            "--model-config",
            type=Path,
            default=None,
            help="TOML or JSON file defining [extractor], [reader], and [judge]",
        )
        _add_role_args(sub, "judge")
        sub.add_argument(
            "--offline-score",
            action="store_true",
            help="Only provenance metrics, skip semantic support",
        )
    report = commands.add_parser("report")
    report.add_argument("runs", type=Path, nargs="+")
    evidence = commands.add_parser(
        "evidence",
        help="Score ranked evidence under shared dataset cutoffs",
    )
    evidence.add_argument("dataset", choices=list(evidence_datasets()))
    evidence.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Prepared dataset directory with cases.jsonl and manifest.json",
    )
    evidence.add_argument("--k", type=positive, default=5)
    source = evidence.add_mutually_exclusive_group(required=True)
    source.add_argument("--system", choices=list(list_systems()))
    source.add_argument(
        "--predictions",
        type=Path,
        help="JSON file of ranked turn or session IDs from another system",
    )
    source.add_argument(
        "--from-run",
        type=Path,
        help="Existing memory_evals run whose replay or scores will be rescored",
    )
    evidence.add_argument(
        "--baseline",
        type=Path,
        help="Earlier evidence output directory containing report.json",
    )
    evidence.add_argument(
        "--require-identical",
        action="store_true",
        help="Fail if any ordered ranked response differs from --baseline",
    )
    evidence.add_argument(
        "--recall-mode", choices=["recall", "search"], default="recall"
    )
    evidence.add_argument("--max-context-chars", type=positive, default=None)
    evidence.add_argument(
        "--model-config",
        type=Path,
        default=None,
        help="TOML or JSON file defining [extractor] for --system octop",
    )
    _add_role_args(evidence, "extractor", with_extractor_opts=True)
    compare_evidence = commands.add_parser(
        "compare-evidence",
        help="Compare ranked evidence reports across systems",
    )
    compare_evidence.add_argument("runs", type=Path, nargs="+")
    for sub in (
        check_cmd,
        prep,
        run,
        again,
        rescore,
        report,
        evidence,
        compare_evidence,
    ):
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "dashboard":
        from memory_evals.dashboard.server import serve

        if args.port > 65535:
            parser.error("Invalid port")
        return serve(args.port)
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
        from memory_evals.systems.octop.snapshot import query_checkpoint

        return recall_again(args.source, args.out, args.k, query_checkpoint)
    if args.command == "compare-evidence":
        from memory_evals.runner.evidence import compare_reports

        return compare_reports(args.runs, args.out)
    if args.command == "evidence":
        from memory_evals.runner.evidence import evaluate

        if args.require_identical and not args.baseline:
            parser.error("--require-identical needs --baseline")
        system = None
        models = None
        if args.system:
            extractor_spec = None
            if args.system == "octop":
                file_config = (
                    load_model_config(args.model_config) if args.model_config else None
                )
                extractor_spec = resolve_model_spec(
                    "extractor",
                    overrides=_role_overrides(args, "extractor"),
                    file_config=file_config,
                )
                models = {"extractor": extractor_spec}
            system = _make_system(
                args.system,
                extractor_spec,
                args.recall_mode,
                args.max_context_chars,
            )
        report = evaluate(
            args.dataset,
            args.data,
            args.out,
            k=args.k,
            predictions=args.predictions,
            from_run=args.from_run,
            system=system,
            baseline=args.baseline,
            strict=args.require_identical,
            models=models,
        )
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        if report.get("changed_responses"):
            raise SystemExit(
                f"{len(report['changed_responses'])} search responses changed, see {args.out}"
            )
        return

    file_config = load_model_config(args.model_config) if args.model_config else None
    judge_spec = resolve_model_spec(
        "judge",
        overrides=_role_overrides(args, "judge"),
        file_config=file_config,
    )
    reader_spec = resolve_model_spec(
        "reader",
        overrides=_role_overrides(args, "reader"),
        file_config=file_config,
    )
    if args.command == "run":
        if args.mcq_only and (args.dataset != "personamem" or args.replay_only):
            parser.error("--mcq-only requires a PersonaMem V1 scoring run")
        if (args.resume_from is None) != (args.from_session is None):
            parser.error("Use --resume-from and --from-session together")
        if args.resume_from is not None and args.system != "octop":
            parser.error("Session resume requires --system octop")
        profile = PROFILES[args.dataset]
        if profile.mode == "task":
            parser.error(profile.note)
        if (
            args.offline_score
            and not args.replay_only
            and profile.mode in {"fact", "context", "mcq"}
        ):
            parser.error(
                "This dataset requires a model for scoring. Choose --replay-only to postpone scoring."
            )
        extractor_spec = resolve_model_spec(
            "extractor",
            overrides=_role_overrides(args, "extractor"),
            file_config=file_config,
        )
        factory = partial(
            _make_system,
            args.system,
            extractor_spec,
            args.recall_mode,
            args.max_context_chars,
        )
        system = factory()
        prepared = args.data.is_dir() or args.resume_from is not None
        replay(
            args.dataset,
            args.data,
            args.out,
            system,
            workers=args.workers,
            system_factory=factory,
            limit_users=args.users if prepared else args.users or 1,
            limit_sessions=args.sessions if prepared else args.sessions or 1,
            k=args.k,
            checkpoints=args.checkpoints,
            resume_from=args.resume_from,
            from_session=args.from_session,
            models={
                "extractor": extractor_spec if args.system == "octop" else None,
                "reader": reader_spec,
                "judge": None
                if (args.replay_only or args.offline_score or args.mcq_only)
                else judge_spec,
            },
        )
        if args.replay_only:
            return
    print(
        json.dumps(
            score(
                args.out,
                judge_spec.model,
                judge_spec.provider,
                offline=args.offline_score,
                judge_spec=judge_spec,
                reader_spec=reader_spec,
                personamem_raw=args.personamem_raw,
                mcq_only=args.mcq_only,
                workers=args.workers,
                source=getattr(args, "source", None),
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
