"""Offline ranked-evidence comparison across local runs and imported systems."""

from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from memory_evals.cli import main
from memory_evals.core.files import digest, dump
from memory_evals.runner.evidence import compare_reports, evaluate
from memory_evals.runner.replay import replay
from memory_evals.systems.registry import create_system


def _write_cases(folder: Path, dataset: str, unit: dict, mode: str) -> Path:
    folder.mkdir(parents=True)
    cases = folder / "cases.jsonl"
    payload = json.dumps(unit, ensure_ascii=False) + "\n"
    cases.write_text(payload, encoding="utf-8")
    dump(
        folder / "manifest.json",
        {
            "dataset": dataset,
            "mode": mode,
            "sha256": digest(cases),
            "units": 1,
        },
    )
    return folder


def _locomo_unit():
    return {
        "user": "conv0",
        "sessions": [
            {
                "id": "session_1",
                "dialogue": [
                    {
                        "id": "D1:1",
                        "role": "user",
                        "content": "Alice likes tea",
                        "timestamp": "2026-01-01T00:00:00",
                    }
                ],
                "questions": [],
                "points": [],
                "excluded": {},
            },
            {
                "id": "session_2",
                "dialogue": [
                    {
                        "id": "D2:1",
                        "role": "user",
                        "content": "Alice now prefers coffee",
                        "timestamp": "2026-01-02T00:00:00",
                    }
                ],
                "questions": [
                    {
                        "id": "q0",
                        "question": "What does Alice like?",
                        "answer": "coffee",
                        "kind": 1,
                        "evidence": ["D2:1"],
                    },
                    {
                        "id": "n0",
                        "question": "Unknown brand?",
                        "answer": None,
                        "kind": "abstain",
                        "evidence": [],
                        "abstain": True,
                    },
                ],
                "points": [],
                "excluded": {},
            },
        ],
    }


def _session_unit():
    return {
        "user": "unit",
        "sessions": [
            {
                "id": "s1",
                "dialogue": [
                    {
                        "id": "t1",
                        "role": "user",
                        "content": "private-history-1",
                        "timestamp": "2026-01-01T00:00:00Z",
                    }
                ],
                "questions": [
                    {
                        "id": "q",
                        "question": "private-history-1",
                        "evidence": ["s1"],
                        "kind": "single",
                    }
                ],
                "points": [],
                "excluded": {},
            },
            {
                "id": "s2",
                "dialogue": [
                    {
                        "id": "t2",
                        "role": "user",
                        "content": "later",
                        "timestamp": "2026-01-02T00:00:00Z",
                    }
                ],
                "questions": [
                    {
                        "id": "n",
                        "question": "missing",
                        "evidence": [],
                        "abstain": True,
                        "kind": "abstain",
                    }
                ],
                "points": [],
                "excluded": {},
            },
        ],
    }


class RankedEvidenceTests(unittest.TestCase):
    def test_import_tencentdb_and_memos_under_shared_cutoffs(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = _write_cases(root / "locomo", "locomo", _locomo_unit(), "turn")
            spec = {
                "dataset": "locomo",
                "sha256": digest(data / "cases.jsonl"),
                "k": 5,
                "mode": "turn",
            }
            tencent = root / "tencentdb.json"
            memos = root / "memos.json"
            tencent.write_text(
                json.dumps(
                    {
                        "system": "tencentdb",
                        "spec": spec,
                        "rows": {"conv0/q0": ["D2:1"], "conv0/n0": []},
                    }
                ),
                encoding="utf-8",
            )
            memos.write_text(
                json.dumps(
                    {
                        "system": "memos <cloud>",
                        "spec": spec,
                        "rows": {"conv0/q0": ["D1:1"], "conv0/n0": ["D1:1"]},
                    }
                ),
                encoding="utf-8",
            )
            local = root / "full"
            evaluate(
                "locomo",
                data,
                local,
                k=5,
                system=create_system("full-context"),
            )
            imported = root / "tencent"
            report = evaluate(
                "locomo",
                data,
                imported,
                k=5,
                predictions=tencent,
                baseline=local,
            )
            self.assertEqual(report["summary"]["all@k"], 1)
            self.assertIsNone(report["summary"]["p95_ms"])
            self.assertEqual(report["environment"]["system"], "tencentdb")
            weaker = root / "memos-out"
            weak = evaluate("locomo", data, weaker, k=5, predictions=memos)
            self.assertEqual(weak["summary"]["hit@k"], 0)
            self.assertEqual(weak["summary"]["nonempty_negative"], 1)
            comparison = root / "compare"
            index = compare_reports([local, imported, weaker], comparison)
            self.assertEqual(
                [item["system"] for item in index["systems"]],
                ["full-context", "tencentdb", "memos <cloud>"],
            )
            html = (comparison / "index.html").read_text(encoding="utf-8")
            self.assertIn("memos &lt;cloud&gt;", html)
            self.assertNotIn("memos <cloud>", html)
            self.assertTrue(
                all(
                    "Alice likes tea" not in path.read_text(encoding="utf-8")
                    for path in imported.iterdir()
                    if path.is_file()
                )
            )

    def test_session_mode_maps_visible_turns(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = _write_cases(
                root / "longmemeval-s", "longmemeval-s", _session_unit(), "session"
            )
            pred = root / "tencentdb.json"
            pred.write_text(
                json.dumps(
                    {
                        "system": "tencentdb",
                        "spec": {
                            "dataset": "longmemeval-s",
                            "sha256": digest(data / "cases.jsonl"),
                            "k": 5,
                            "mode": "session",
                        },
                        "rows": {"unit/q": ["t1"], "unit/n": []},
                    }
                ),
                encoding="utf-8",
            )
            report = evaluate(
                "longmemeval-s", data, root / "out", k=5, predictions=pred
            )
            self.assertEqual(report["rows"]["unit/q"]["ranked"], ["s1"])
            self.assertEqual(report["summary"]["hit@k"], 1)

    def test_from_run_matches_offline_replay(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = _write_cases(root / "locomo", "locomo", _locomo_unit(), "turn")
            run = root / "replay"
            replay(
                "locomo",
                data,
                run,
                create_system("full-context"),
                limit_users=None,
                limit_sessions=None,
                k=5,
            )
            report = evaluate("locomo", data, root / "evidence", k=5, from_run=run)
            self.assertEqual(report["summary"]["hit@k"], 1)
            self.assertEqual(report["environment"]["system"], "full-context")

    def test_cli_compare_and_reject_invalid_predictions(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = _write_cases(root / "locomo", "locomo", _locomo_unit(), "turn")
            spec = {
                "dataset": "locomo",
                "sha256": digest(data / "cases.jsonl"),
                "k": 5,
                "mode": "turn",
            }
            good = {
                "system": "memos",
                "spec": spec,
                "rows": {"conv0/q0": ["D2:1"], "conv0/n0": []},
            }
            pred = root / "memos.json"
            pred.write_text(json.dumps(good), encoding="utf-8")
            with patch(
                "sys.argv",
                [
                    "memory-evals",
                    "evidence",
                    "locomo",
                    "--data",
                    str(data),
                    "--predictions",
                    str(pred),
                    "--out",
                    str(root / "first"),
                ],
            ):
                main()
            with patch(
                "sys.argv",
                [
                    "memory-evals",
                    "evidence",
                    "locomo",
                    "--data",
                    str(data),
                    "--system",
                    "no-memory",
                    "--out",
                    str(root / "empty"),
                ],
            ):
                main()
            with patch(
                "sys.argv",
                [
                    "memory-evals",
                    "compare-evidence",
                    str(root / "first"),
                    str(root / "empty"),
                    "--out",
                    str(root / "cmp"),
                ],
            ):
                main()
            self.assertIn(
                "memos", (root / "cmp/index.html").read_text(encoding="utf-8")
            )

            cases = {
                "future": {"conv0/q0": ["D9:1"], "conv0/n0": []},
                "missing": {"conv0/q0": ["D2:1"]},
                "extra": {"conv0/q0": ["D2:1"], "conv0/n0": [], "conv0/z": []},
                "repeat": {"conv0/q0": ["D2:1", "D2:1"], "conv0/n0": []},
                "over-budget": {"conv0/q0": ["D2:1"] * 6, "conv0/n0": []},
            }
            for name, rows in cases.items():
                payload = dict(good, rows=rows)
                path = root / f"{name}.json"
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(ValueError):
                    evaluate(
                        "locomo",
                        data,
                        root / name,
                        k=5,
                        predictions=path,
                    )
                self.assertFalse((root / name / "report.json").exists())

            wrong = dict(good)
            wrong["spec"] = dict(spec, sha256="0" * 64)
            path = root / "wrong.json"
            path.write_text(json.dumps(wrong), encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate("locomo", data, root / "wrong-out", k=5, predictions=path)

            dup = root / "dup.json"
            dup.write_text(
                json.dumps(good).replace(
                    '"conv0/n0": []', '"conv0/n0": [], "conv0/n0": []'
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                evaluate("locomo", data, root / "dup-out", k=5, predictions=dup)

            future_history = _locomo_unit()
            future_history["sessions"][0]["questions"] = [
                {
                    "id": "early",
                    "question": "too soon",
                    "evidence": ["D2:1"],
                    "kind": 1,
                }
            ]
            bad = _write_cases(root / "future-data", "locomo", future_history, "turn")
            with self.assertRaises(ValueError):
                evaluate(
                    "locomo",
                    bad,
                    root / "future-history",
                    k=5,
                    system=create_system("no-memory"),
                )

    def test_strict_baseline_detects_changed_rankings(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = _write_cases(root / "locomo", "locomo", _locomo_unit(), "turn")
            evaluate(
                "locomo",
                data,
                root / "base",
                k=5,
                system=create_system("full-context"),
            )
            evaluate(
                "locomo",
                data,
                root / "same",
                k=5,
                system=create_system("full-context"),
                baseline=root / "base",
                strict=True,
            )
            report = json.loads((root / "same/report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["changed_responses"], [])
            path = root / "base/report.json"
            old = json.loads(path.read_text(encoding="utf-8"))
            old["rows"]["conv0/n0"]["response_sha256"] = hashlib.sha256(
                b"x"
            ).hexdigest()
            path.write_text(json.dumps(old), encoding="utf-8")
            changed = evaluate(
                "locomo",
                data,
                root / "diff",
                k=5,
                system=create_system("full-context"),
                baseline=root / "base",
                strict=True,
            )
            self.assertEqual(changed["changed_responses"], ["conv0/n0"])
