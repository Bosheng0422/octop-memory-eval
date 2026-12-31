"""Pure fixture checks for range boundaries, ordering and independent worker state."""

import json
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from memory_evals.evaluators.parallel import assess_parallel
from memory_evals.evaluators.scoring import assess
from memory_evals.providers.metering import UsageAccumulator


def fixture(user, index):
    return dict(
        user=user,
        points=[],
        excluded={},
        trace=dict(
            session_id=f"s{index}",
            raw=dict(ids=["m0"] if not index else ["m1"], submitted=1, count=1),
            candidates=[],
            atoms=[],
            active_atom_count=0,
            decisions=[],
            extraction=dict(warnings=[]),
        ),
        questions=[]
        if not index
        else [
            dict(
                id="q",
                kind="test",
                rendered="a",
                latency_ms=1,
                evidence=["s0"],
                snippets=[dict(source_id="m0", layer="raw", text="a")],
            )
        ],
    )


class ScoringWorkerTests(unittest.TestCase):
    def test_ranges_preserve_order_session_history_and_prior_scores(self):
        users = [f"样本{i}" for i in range(19)]
        rows = [fixture(user, i) for user in users for i in range(2)]
        saved = {
            (u, "s1", "q"): dict(supported=(i % 2 == 0)) for i, u in enumerate(users)
        }
        expected = list(assess(rows, None, mode="session", saved=dict(saved)))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "rows.jsonl"
            path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            with path.open("rb") as stream:
                actual = list(assess_parallel(stream, 16, "session", None, None, saved))
        self.assertEqual(actual, expected)
        self.assertEqual(saved, {})
        self.assertEqual(actual[-1]["questions"][0]["ranked"][0]["sources"], ["s0"])

    def test_usage_is_merged_once_per_unit_and_role(self):
        def recorded(ms):
            meter = UsageAccumulator()
            meter.record(latency_ms=ms, usage=None)
            return meter.snapshot()

        def submit(_, path, unit, bounds, mode, judge_spec, reader_spec):
            self.assertEqual((judge_spec, reader_spec), ("judge", "reader"))
            future = Future()
            future.set_result(([unit], [recorded(10), recorded(20)]))
            return future

        judge = SimpleNamespace(spec="judge", accumulator=UsageAccumulator())
        client = SimpleNamespace(spec="reader", accumulator=UsageAccumulator())
        reader = SimpleNamespace(client=client, legacy=None)
        with (
            tempfile.TemporaryFile() as stream,
            patch("memory_evals.evaluators.parallel.ProcessPoolExecutor") as pool,
        ):
            pool.return_value.__enter__.return_value.submit.side_effect = submit
            stream.write(b'{"user":"one"}\n{"user":"two"}\n')
            stream.seek(0)
            units = list(assess_parallel(stream, 2, "mcq", judge, reader, None))
        self.assertEqual(units, [1, 2])
        self.assertEqual(judge.accumulator.summary()["total_latency_ms"], 20)
        self.assertEqual(client.accumulator.summary()["total_latency_ms"], 40)

    def test_cli_forwards_run_and_append_settings_without_starting_a_worker(self):
        from memory_evals import cli

        for command in ("score", "run"):
            argv = ["memory-evals", command, "--out", "unused", "--workers", "16"]
            if command == "run":
                argv.extend(["locomo", "--system", "no-memory", "--data", "."])
            with (
                self.subTest(command=command),
                patch("sys.argv", argv),
                patch.object(cli, "replay") as replay,
                patch.object(cli, "score", return_value={}) as score,
                patch.object(cli, "_make_system"),
            ):
                cli.main()
                self.assertEqual(score.call_args.kwargs["workers"], 16)
                if command == "run":
                    self.assertEqual(replay.call_args.kwargs["workers"], 16)
                else:
                    replay.assert_not_called()
