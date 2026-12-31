"""Local dashboard contract, including a real offline CLI subprocess."""

import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from memory_evals.core.files import digest, dump
from memory_evals.core.progress import workload
from memory_evals.dashboard.artifacts import datasets, inspect_run, runs, verdict
from memory_evals.dashboard.jobs import Dashboard
from memory_evals.dashboard.server import ASSETS, handler_for
from memory_evals.dashboard.tracking import Tracker, tail
from memory_evals.datasets.common import case, question, session


def prepare_fixture(root):
    s = session(
        "s1", [dict(id="e", role="user", content="Beacon selected the label amber")]
    )
    unit = case("user1", [s], [question("q1", "Which label?", "amber", refs=["e"])])
    folder = root / "datasets/prepared/locomo"
    folder.mkdir(parents=True)
    path = folder / "cases.jsonl"
    path.write_text(json.dumps(unit) + "\n", encoding="utf-8")
    dump(
        folder / "manifest.json",
        dict(
            dataset="locomo",
            mode="turn",
            file=path.name,
            sha256=digest(path),
            units=1,
            counts=dict(queries=1, sessions=1, turns=1),
        ),
    )


def request(
    app,
    path,
    body=None,
    host="127.0.0.1:8771",
    origin="http://127.0.0.1:8771",
    header=True,
):
    method = "GET" if body is None else "POST"
    payload = b"" if body is None else json.dumps(body).encode()
    headers = [
        f"{method} {path} HTTP/1.1",
        f"Host: {host}",
        f"Origin: {origin}",
        f"Content-Length: {len(payload)}",
        "Content-Type: application/json",
    ]
    if header:
        headers.append("X-Eval-UI: 1")
    sock = Mock()
    sock.makefile.return_value = io.BytesIO(
        ("\r\n".join(headers) + "\r\n\r\n").encode() + payload
    )
    handler_for(app)(sock, ("127.0.0.1", 9020), None)
    raw = b"".join(c.args[0] for c in sock.sendall.call_args_list)
    head, _, data = raw.partition(b"\r\n\r\n")
    return int(head.split()[1]), data


class DashboardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(
            patch.dict(
                os.environ,
                {"PYTHONPATH": str(Path(__file__).resolve().parents[1])},
                clear=True,
            )
        )
        self.app = Dashboard(self.root)

    def finish(self, data):
        job = self.app.start(data)
        deadline = time.monotonic() + 20
        while self.app.status()["status"] == "running" and time.monotonic() < deadline:
            time.sleep(0.05)
        if self.app.active:
            self.app.cancel(job["id"])
            self.fail("CLI job timed out")
        self.assertEqual(self.app.status()["status"], "done", self.app.status())
        return job["run"]

    def test_offline_job_catalog_index_and_score_alignment(self):
        prepare_fixture(self.root)
        items = datasets(self.root)
        self.assertEqual(len(items), 17)
        self.assertEqual([d["key"] for d in items if d["ready"]], ["locomo"])
        rid = self.finish(
            dict(
                action="offline", dataset="locomo", limit=1, k=5, system="full-context"
            )
        )
        self.assertEqual(runs(self.root)[0]["id"], rid)
        job = self.app.status()
        self.assertEqual(job["phase"], "summary")
        self.assertEqual(
            (
                job["sessions"],
                job["turns"],
                job["recalled"],
                job["evaluated"],
                job["valid"],
                job["scored"],
            ),
            (1, 1, 1, 1, 1, 1),
        )
        status, body = request(Dashboard(self.root), "/api/progress?id=" + rid)
        self.assertEqual(status, 200)
        history = json.loads(body)
        self.assertEqual(history["job"]["status"], "done")
        self.assertIn("报告已生成", history["lines"][-1])
        self.assertNotIn("amber", str(history))
        self.assertNotIn("Which label?", str(history))
        record = inspect_run(self.root, rid)
        self.assertEqual(record["run"]["hit"]["hits"], 1)
        self.assertEqual(record["questions"][0]["status"], "hit")
        session_row = inspect_run(self.root, rid, 0)
        self.assertEqual(session_row["trace"]["raw"]["events"][0]["id"], "e")
        self.assertEqual(session_row["score"]["questions"][0]["id"], "q1")
        with self.assertRaises(FileNotFoundError):
            inspect_run(self.root, rid, -1)
        with self.assertRaises(ValueError):
            self.app.start(dict(action="score", source=rid))
        path = self.root / rid / "scores.jsonl"
        path.write_text(path.read_text().replace("q1", "q2"))
        with self.assertRaisesRegex(ValueError, "不匹配"):
            inspect_run(self.root, rid)

    def test_append_score_without_reextraction(self):
        # No memory means no context. The scorer can reject this without an LLM.
        prepare_fixture(self.root)
        rid = self.finish(
            dict(action="replay", dataset="locomo", limit=0, k=3, system="no-memory")
        )
        before = digest(self.root / rid / "replay.jsonl")
        self.assertEqual(self.app.status()["evaluated"], 0)
        self.assertEqual(
            inspect_run(self.root, rid)["questions"][0]["status"], "unrated"
        )
        self.assertEqual(self.finish(dict(action="score", source=rid)), rid)
        job = self.app.status()
        self.assertEqual(
            (job["total"]["queries"], job["evaluated"], job["sessions"]), (1, 1, 1)
        )
        log = (self.root / rid / "progress.log").read_text()
        self.assertIn("仅回放与召回", log)
        self.assertIn("复用回放并追加判分", log)
        self.assertEqual(log.count("写入 1 条消息"), 1)
        self.assertEqual(before, digest(self.root / rid / "replay.jsonl"))
        record = inspect_run(self.root, rid)
        self.assertEqual(record["run"]["support"]["total"], 1)
        self.assertEqual(record["questions"][0]["status"], "unsupported")
        self.assertEqual(
            inspect_run(self.root, rid, 0)["score"]["questions"][0]["sufficiency"][
                "reason"
            ],
            "empty context",
        )

    def test_preview_selected_units_and_reject_unregistered_input(self):
        prepare_fixture(self.root)
        folder = self.root / "datasets/prepared/locomo"
        second = case(
            "u2",
            [
                session("a", [dict(id="1", role="user", content="hi")]),
                session("b", [dict(id="2", role="user", content="bye")]),
            ],
        )
        with (folder / "cases.jsonl").open("a") as f:
            print(json.dumps(second), file=f)
        info = json.loads((folder / "manifest.json").read_text())
        info.update(units=2, counts=dict(sessions=3, queries=1, turns=3))
        dump(folder / "manifest.json", info)
        url = "/api/plan?dataset=locomo&limit="
        self.assertEqual(
            json.loads(request(self.app, url + "1")[1]),
            dict(units=1, sessions=1, turns=1, queries=1),
        )
        self.assertEqual(json.loads(request(self.app, url + "0")[1])["sessions"], 3)
        self.assertEqual(request(self.app, url + "3")[0], 400)
        self.assertEqual(
            request(self.app, "/api/plan?dataset=../locomo&limit=1")[0], 400
        )
        self.assertEqual(request(self.app, "/api/progress?id=runs/../.cache")[0], 400)

    def test_parallel_plan_offline_execution_and_limits(self):
        prepare_fixture(self.root)
        folder = self.root / "datasets/prepared/locomo"
        data = folder / "cases.jsonl"
        first = json.loads(data.read_text())
        with data.open("a") as out:
            for uid in ("another", "last"):
                print(json.dumps(dict(first, user=uid)), file=out)
        meta = json.loads((folder / "manifest.json").read_text())
        meta.update(
            units=3, counts=dict(queries=3, sessions=3, turns=3), sha256=digest(data)
        )
        dump(folder / "manifest.json", meta)
        url = "/api/plan?dataset=locomo&limit=2&details=1"
        self.assertEqual(
            json.loads(request(self.app, url)[1]),
            dict(
                dataset_units=3,
                unit_ids=["user1", "another"],
                units=2,
                sessions=2,
                turns=2,
                queries=2,
            ),
        )
        opts = dict(
            action="offline", dataset="locomo", limit=2, k=5, system="full-context"
        )
        for n in [0, 17, True, 1.1, "2.0", None]:
            self.assertEqual(
                request(self.app, "/api/start", dict(opts, workers=n))[0], 400
            )
        rid = self.finish(dict(opts, workers="3"))
        job = self.app.status()
        self.assertEqual(
            (job["units_done"], job["workers"], job["active_units"]), (2, 2, [])
        )
        self.assertEqual(
            (job["sessions"], job["turns"], job["recalled"], job["evaluated"]),
            (2, 2, 2, 2),
        )
        meta = json.loads((self.root / rid / "manifest.json").read_text())
        self.assertEqual(meta["unit_ids"], ["user1", "another"])
        self.assertEqual((meta["dataset_units"], meta["workers"]), (3, 2))
        self.assertEqual(
            [s["user"] for s in inspect_run(self.root, rid)["sessions"]],
            meta["unit_ids"],
        )
        self.assertIn("单元 2 ·", (self.root / rid / "progress.log").read_text())

    def test_live_jobs_are_independent_by_dataset_and_worker_limit(self):
        prepare_fixture(self.root)
        opts = dict(action="run", system="no-memory", limit=0, workers="16")
        code, state = request(self.app, "/api/state")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(state)["max_workers"], 16)
        folder = self.root / "datasets/prepared/longmemeval-s"
        folder.mkdir()
        data = folder / "cases.jsonl"
        data.touch()
        dump(
            folder / "manifest.json",
            dict(
                dataset="longmemeval-s",
                mode="session",
                file=data.name,
                units=16,
                counts={"sessions": 16},
            ),
        )
        self.assertEqual(
            request(self.app, "/api/plan?dataset=longmemeval-s&limit=16")[0], 400
        )
        data.write_text("".join(json.dumps(dict(user=i)) + "\n" for i in range(16)))
        first, second = Mock(), Mock()
        with (
            patch(
                "memory_evals.dashboard.jobs.subprocess.Popen",
                side_effect=[first, second],
            ) as launch,
            patch("memory_evals.dashboard.jobs.threading.Thread.start"),
            patch.object(self.app, "_stop") as stop,
        ):

            def submit(dataset):
                code, result = request(
                    self.app, "/api/start", dict(opts, dataset=dataset)
                )
                self.assertEqual(code, 202)
                return json.loads(result)

            self.assertEqual(
                request(
                    self.app,
                    "/api/start",
                    dict(opts, dataset="longmemeval-s", workers=17),
                )[0],
                400,
            )
            a = submit("longmemeval-s")
            args = launch.call_args.args[0]
            self.assertEqual(args[args.index("--workers") + 1], "16")
            self.assertEqual((a["workers"], a["score_workers"]), (16, 16))
            b = submit("locomo")
            self.assertEqual(b["workers"], 1)
            self.assertEqual(
                request(self.app, "/api/start", dict(opts, dataset="locomo"))[0], 400
            )
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(
                json.loads(request(self.app, "/api/job")[1])["id"], b["id"]
            )
            for job in (a, b):
                rid = job["run"]
                self.assertEqual(
                    json.loads(request(self.app, "/api/progress?id=" + rid)[1])["job"][
                        "id"
                    ],
                    job["id"],
                )
                (self.root / rid).mkdir(parents=True)
                self.app.active[job["id"]][1].record("unit test", force=True)
            live = json.loads(request(self.app, "/api/state")[1])
            self.assertEqual(
                {r["id"]: r["status"] for r in live["runs"]},
                {a["run"]: "running", b["run"]: "running"},
            )
            self.assertEqual(request(self.app, "/api/cancel", dict(id=a["id"]))[0], 200)
            stop.assert_called_once_with(first)
            jobs = json.loads(request(self.app, "/api/jobs")[1])["jobs"]
            self.assertEqual(
                [(j["id"], j["status"]) for j in jobs],
                [(b["id"], "running"), (a["id"], "stopping")],
            )
            first.stdout = io.StringIO("")
            first.wait.return_value = -15
            self.app._monitor(*self.app.active[a["id"]])
            self.assertEqual(self.app.status()["id"], b["id"])
            self.assertEqual(
                json.loads(request(self.app, "/api/progress?id=" + a["run"])[1])["job"][
                    "status"
                ],
                "cancelled",
            )
            self.assertEqual(request(self.app, "/api/cancel", dict(id=a["id"]))[0], 400)
            self.app.terminate()
            stop.assert_called_with(second)

    def test_existing_personamem_replay_can_request_sixteen_scoring_workers(self):
        folder = self.root / "runs/existing"
        folder.mkdir(parents=True)
        (folder / "replay.jsonl").touch()
        dump(
            folder / "manifest.json",
            dict(
                dataset="personamem",
                sessions=32,
                workload=dict(units=32, sessions=32, queries=32, turns=32),
            ),
        )
        with (
            patch("memory_evals.dashboard.jobs.subprocess.Popen") as launch,
            patch("memory_evals.dashboard.jobs.threading.Thread.start"),
        ):
            opts = dict(action="score", source="runs/existing")
            self.assertEqual(
                request(self.app, "/api/start", dict(opts, workers=17))[0], 400
            )
            job = self.app.start(dict(opts, workers=16))
            args = launch.call_args.args[0]
            self.assertEqual(args[args.index("--workers") + 1], "16")
            self.assertEqual(job["score_workers"], 16)
            self.assertEqual(set(job["models"]), {"reader", "judge"})

    def test_parallel_progress_counts_out_of_order_events_once(self):
        job = dict(
            id="parallel",
            run="runs/parallel",
            action="replay",
            status="running",
            started=1,
            sessions=0,
            workers=2,
        )
        tracker = Tracker(self.root, job)
        tracker.event("plan", dict(units=2, sessions=4, turns=6, queries=2))

        def send(event, worker, current, **values):
            payload = dict(values, worker_unit=worker, worker_session=current)
            self.assertTrue(
                tracker.consume("@memory-eval " + json.dumps([event, payload]))
            )

        for worker, session_no in [(1, 1), (2, 4)]:
            send("unit", worker, 0, unit=worker)
            send("ingest", worker, 0, messages=3, session=session_no)
            send("request", worker, session_no)
        self.assertEqual(job["active_units"], [1, 2])
        send("response", 2, 4, ms=50)
        self.assertTrue(job["waiting"])
        send("extracted", 2, 4, candidates=1, atoms=1, episodes=0)
        send("recalled", 2, 4, recalled=2, hits=1)
        send("flushed", 2, 4, sessions=4, messages=1, turns=1)
        send("unit_done", 2, 4, unit=2)
        self.assertEqual(job["active_units"], [1])
        self.assertEqual(
            (job["extracted"], job["recalled"], job["sessions"]), (1, 1, 0)
        )
        send("response", 1, 1, ms=300)
        self.assertFalse(job["waiting"])
        send("extracted", 1, 1, candidates=1, atoms=1, episodes=0)
        send("flushed", 1, 1, sessions=1, messages=3, turns=3)
        tracker.event("committed", dict(sessions=1))
        self.assertEqual((job["extracted"], job["turns"], job["sessions"]), (2, 4, 1))
        self.assertEqual(job["units_done"], 1)

    def test_compact_history_prefix_counts_repeated_byte_offsets(self):
        dump(self.root / "manifest.json", dict(units=3, counts={}))
        (self.root / "history.jsonl").write_text('["a",[{},{}]]\n')
        (self.root / "cases.jsonl").write_text(
            '{"trajectory_ids":["a"],"offsets":[0]}\n' * 3
        )
        self.assertEqual(
            workload(self.root, 2), dict(units=2, sessions=2, queries=2, turns=4)
        )

    def test_interrupted_extraction_keeps_last_complete_session_and_safe_log(self):
        path = self.root / "runs/partial"
        path.mkdir(parents=True)
        row = dict(
            user="u", trace=dict(session_id="s1", raw=dict(count=1)), questions=[]
        )
        (path / "replay.jsonl").write_text(json.dumps(row) + "\n")
        job = dict(
            id="sample",
            run="runs/partial",
            dataset="personamem",
            status="running",
            action="replay",
            started=1,
            system="octop",
            sessions=0,
            k=5,
            models={},
        )
        tracker = Tracker(self.root, job)
        tracker.event("plan", dict(units=1, sessions=2, turns=3, queries=1))
        tracker.event("ingest", dict(session=1, messages=1))
        tracker.event(
            "extracted",
            dict(candidates=2, atoms=1, episodes=0, truncated=1, split_recovered=1),
        )
        self.assertEqual(
            (job["truncated"], job["split_recovered"], job["extraction_failed"]),
            (1, 1, 0),
        )
        self.assertIn("截断后拆分提炼成功", job["message"])
        tracker.event("flushed", dict(sessions=1, turns=1))
        tracker.event("ingest", dict(session=2, messages=2))
        tracker.event("request", {"max_tokens": 4096})
        self.assertIn("输出上限 4096", job["message"])
        tracker.event(
            "response", {"ms": 130, "completion_tokens": 2048, "reasoning_tokens": 1720}
        )
        self.assertIn("其中推理 1720", job["message"])
        tracker.event("request", {})
        self.assertTrue(job["waiting"])
        tracker.finish(
            1, "TokenHub completion reached the output token limit private-key"
        )
        self.assertNotIn("private-key", str(tail(path / "progress.log")))
        self.assertIn("长度限制", job["message"])
        self.assertEqual(job["status"], "failed")
        self.assertEqual(
            (job["sessions"], job["session"], job["turns"], job["recalled"]),
            (1, 2, 1, 0),
        )
        self.assertEqual(runs(self.root)[0]["status"], "failed")
        self.assertEqual(len(inspect_run(self.root, job["run"])["sessions"]), 1)

    def test_live_view_ignores_incomplete_lines_and_cannot_score(self):
        path = self.root / "runs/open"
        path.mkdir(parents=True)
        row = dict(
            user="u", trace=dict(session_id="s1", raw=dict(count=1)), questions=[]
        )
        (path / "replay.jsonl").write_text(json.dumps(row) + '\n{"user":')
        job = dict(
            run="runs/open",
            sessions=1,
            status="running",
            dataset="locomo",
            k=5,
            system="octop",
            started=1,
            models={"extractor": "example"},
        )
        self.assertEqual(runs(self.root), [])
        self.assertTrue(runs(self.root, job)[0]["partial"])
        result = inspect_run(self.root, job["run"], job=job)
        self.assertEqual([s["id"] for s in result["sessions"]], ["s1"])
        self.assertEqual(inspect_run(self.root, job["run"], 0, job), row)
        with self.assertRaises(FileNotFoundError):
            self.app.start(dict(action="score", source=job["run"]))

    def test_qa_retains_question_and_judge_rationale(self):
        folder = self.root / "reports/sample"
        path = folder / "users/0/sessions/3.json"
        path.parent.mkdir(parents=True)
        dump(
            folder / "manifest.json",
            dict(
                dataset="HaluMem-Medium",
                config=dict(judge="J"),
                metrics=dict(question_count=2, grades={"Omission": 1}),
                status="interrupted",
                users=[dict(index=0, sessions=[dict(index=3), dict(index=4)])],
            ),
        )
        dump(
            path,
            dict(
                session_id="u/s3",
                dialogue=[],
                questions=[
                    dict(
                        question="<script>example</script>",
                        prediction="?",
                        grade=dict(label="Omission", reasoning="missing"),
                    )
                ],
            ),
        )
        result = inspect_run(self.root, "reports/sample")
        self.assertEqual(result["questions"][0]["status"], "Omission")
        self.assertEqual(result["run"]["queries"], 2)
        self.assertEqual(
            inspect_run(self.root, "reports/sample", 0)["questions"][0]["grade"][
                "reasoning"
            ],
            "missing",
        )
        self.assertEqual(verdict({}, dict(sufficiency={"supported": None})), "invalid")

    def test_secrets_never_echo_or_follow_endpoint_changes(self):
        cfg = {
            role: dict(
                provider="openai-compat",
                model=role,
                base_url="https://example.test/v1",
                api_key="secret-" + role,
            )
            for role in ("judge", "extractor")
        }
        code, body = request(self.app, "/api/models", cfg)
        self.assertEqual(code, 200)
        self.assertNotIn(b"secret-", body)
        self.assertNotIn("secret-", self.app.file.read_text())
        self.assertNotIn(b"secret-", request(self.app, "/api/state")[1])
        env, frozen = self.app._env(["judge"])
        self.assertEqual(env["EVAL_JUDGE_API_KEY"], "secret-judge")
        self.assertNotIn("EVAL_EXTRACTOR_API_KEY", env)
        self.assertNotIn("secret-", str(frozen))
        restored = Dashboard(self.root)
        self.assertEqual(restored.config()["judge"]["key_status"], "file")
        self.assertEqual(
            restored._env(["judge"])[0]["EVAL_JUDGE_API_KEY"], "secret-judge"
        )
        self.assertNotIn(b"secret-", request(restored, "/api/state")[1])
        self.assertEqual(request(restored, "/.eval-secrets/dashboard.json")[0], 404)
        if os.name == "posix":
            self.assertEqual(restored.key_file.stat().st_mode & 0o777, 0o600)
            self.assertEqual(restored.key_file.parent.stat().st_mode & 0o777, 0o700)
        os.environ.update(
            EVAL_JUDGE_API_KEY="env-secret",
            EVAL_JUDGE_BASE_URL="https://example.test/v1",
        )
        cfg["judge"].update(api_key="", base_url="https://new.test/v1")
        self.assertFalse(self.app.save(cfg)["judge"]["key_status"])
        with self.assertRaisesRegex(ValueError, "API Key"):
            self.app._env(["judge"])

    def test_compat_timeout_survives_restart_and_reaches_job_config(self):
        cfg = {
            role: dict(
                provider="openai-compat",
                base_url="http://127.0.0.1:8772/v1",
                model="local",
                timeout_seconds=timeout,
            )
            for role, timeout in (("extractor", "600"), ("judge", ""))
        }
        self.assertEqual(request(self.app, "/api/models", cfg)[0], 200)
        _, frozen = Dashboard(self.root)._env(["extractor", "judge"])
        self.assertEqual(frozen["extractor"]["timeout_seconds"], 600)
        self.assertNotIn("timeout_seconds", frozen["judge"])
        for invalid in ("0", "-1", "nan", "inf", True):
            cfg["extractor"]["timeout_seconds"] = invalid
            self.assertEqual(request(self.app, "/api/models", cfg)[0], 400)

    def test_save_rotate_clear_and_env_only_survive_restart(self):
        cfg = {
            r: dict(provider="tencent-tokenhub", model="hy4", api_key="fake-" + r)
            for r in ("judge", "extractor")
        }
        self.app.save(cfg)
        cfg["extractor"].update(api_key="", model="hy4-flash")
        cfg["judge"].update(api_key="rotated")
        Dashboard(self.root).save(cfg)
        restarted = Dashboard(self.root)
        env, frozen = restarted._env(["extractor", "judge"])
        self.assertEqual(env["EVAL_EXTRACTOR_API_KEY"], "fake-extractor")
        self.assertEqual(env["EVAL_JUDGE_API_KEY"], "rotated")
        self.assertNotIn("rotated", str(frozen))
        self.assertNotIn("fake-judge", restarted.key_file.read_text())
        cfg["judge"].update(api_key="", clear_key=True)
        restarted.save(cfg)
        self.assertEqual(Dashboard(self.root).config()["judge"]["key_status"], "")
        self.assertNotIn("rotated", restarted.key_file.read_text())
        cfg["extractor"] = dict(provider="ollama", model="local")
        os.environ["TOKENHUB_API_KEY"] = "env-only"
        restarted.save(cfg)
        self.assertFalse(restarted.key_file.exists())
        self.assertEqual(Dashboard(self.root).config()["judge"]["key_status"], "env")
        self.assertNotIn("env-only", restarted.file.read_text())

    def test_credential_binding_and_rollback(self):
        cfg = {
            r: dict(
                provider="openai-compat",
                model=r,
                base_url="https://one.example/v1",
                api_key="old-value",
            )
            for r in ("judge", "extractor")
        }
        self.app.save(cfg)
        cfg["judge"]["api_key"] = "other-value"
        with patch("memory_evals.dashboard.jobs._write", side_effect=OSError("full")):
            self.assertEqual(request(self.app, "/api/models", cfg)[0], 500)
        self.assertEqual(Dashboard(self.root)._key("judge"), "old-value")
        public = json.loads(self.app.file.read_text())
        public["judge"]["base_url"] = "https://different.example/v1"
        self.app.file.write_text(json.dumps(public))
        self.assertFalse(Dashboard(self.root)._key("judge"))
        self.assertEqual(Dashboard(self.root)._key("extractor"), "old-value")

    @unittest.skipUnless(os.name == "posix", "requires Unix permission bits")
    def test_unsafe_file_or_symlink_is_rejected(self):
        cfg = {
            r: dict(provider="tencent-tokenhub", model="hy4", api_key="sample-key")
            for r in ("extractor", "judge")
        }
        self.app.save(cfg)
        path = self.app.key_file
        path.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "权限"):
            Dashboard(self.root)
        path.chmod(0o600)
        path.write_text("invalid sample-key")
        with self.assertRaises(ValueError) as error:
            Dashboard(self.root)
        self.assertNotIn("sample-key", str(error.exception))
        path.unlink()
        target = self.root / "unrelated"
        target.write_text("unchanged")
        path.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "链接"):
            Dashboard(self.root)
        with self.assertRaisesRegex(ValueError, "链接"):
            self.app.save(cfg)
        self.assertEqual(target.read_text(), "unchanged")

    def test_loopback_guard_static_files_and_job_validation(self):
        for asset in ASSETS:
            status, body = request(self.app, asset)
            self.assertEqual(status, 200)
            self.assertTrue(body)
        self.assertEqual(
            request(
                self.app,
                "/api/state",
                host="outside.test",
                origin="http://outside.test",
            )[0],
            403,
        )
        self.assertEqual(
            request(self.app, "/api/start", {}, origin="https://example.org")[0], 403
        )
        self.assertEqual(request(self.app, "/api/start", {}, header=False)[0], 403)
        self.assertEqual(request(self.app, "/api/run?id=runs/../../secrets")[0], 400)
        self.assertEqual(
            request(self.app, "/.cache/eval-dashboard/models.json")[0], 404
        )
        self.assertEqual(
            request(self.app, "/api/start", dict(action="run", dataset="clawwork"))[0],
            400,
        )
        prepare_fixture(self.root)
        invalid = dict(
            dataset="locomo", action="offline", system="full-context", k=5, limit=2
        )
        self.assertEqual(request(self.app, "/api/start", invalid)[0], 400)
        self.assertIsNone(self.app.status())

    @patch("memory_evals.providers.openai_compat.request.urlopen")
    def test_probe_draft_checks_both_tiers_without_saving(self, send):
        old = self.app.config()
        payload = dict(
            role="extractor",
            provider="openai-compat",
            model="small",
            model_heavy="large",
            api_key="draft-secret",
            base_url="https://example.test/v1",
        )
        send.return_value.__enter__.return_value.read.return_value = json.dumps(
            {"choices": [{"message": {"content": '{"candidates":[]}'}}]}
        ).encode()
        code, raw = request(self.app, "/api/probe", payload)
        self.assertEqual(code, 200)
        body = json.loads(raw)
        self.assertTrue(body["ok"])
        self.assertEqual([c["tier"] for c in body["checks"]], ["light", "heavy"])
        self.assertTrue(all(c["elapsed_ms"] >= 0 for c in body["checks"]))
        self.assertEqual(
            [json.loads(c.args[0].data)["model"] for c in send.call_args_list],
            ["small", "large"],
        )
        for call in send.call_args_list:
            req = call.args[0]
            self.assertEqual(req.get_header("Authorization"), "Bearer draft-secret")
            self.assertNotIn("Authorization", req.headers)
            self.assertEqual(
                json.loads(req.data)["response_format"]["type"], "json_object"
            )
            self.assertEqual(call.kwargs["timeout"], 30)
        self.assertNotIn(b"draft-secret", raw)
        self.assertEqual(old, self.app.config())
        self.assertFalse(self.app.folder.exists())
        self.assertIsNone(self.app.status())

    @patch("memory_evals.providers.openai_compat.request.urlopen")
    def test_probe_uses_matching_key_only_and_redacts_errors(self, send):
        model = dict(
            provider="openai-compat", model="small", base_url="https://example.test/v1"
        )
        self.app.save(
            {r: dict(**model, api_key="saved-" + r) for r in ("extractor", "judge")}
        )
        draft = dict(**model, role="judge", api_key="")
        for change in [
            dict(clear_key=True),
            dict(base_url="https://other.test/v1"),
            dict(role="reader"),
        ]:
            self.assertEqual(request(self.app, "/api/probe", draft | change)[0], 400)
        self.assertEqual(request(self.app, "/api/probe", draft, header=False)[0], 403)
        send.assert_not_called()
        send.side_effect = HTTPError(
            model["base_url"],
            401,
            "saved-judge",
            {},
            io.BytesIO(b"private response data"),
        )
        code, raw = request(self.app, "/api/probe", draft)
        send.assert_called_once()
        req = send.call_args.args[0]
        self.assertEqual(req.get_header("Authorization"), "Bearer saved-judge")
        self.assertEqual(json.loads(req.data)["response_format"]["type"], "json_schema")
        self.assertEqual(code, 200)
        self.assertFalse(json.loads(raw)["ok"])
        self.assertIn(b"401", raw)
        self.assertNotIn(b"saved-judge", raw)
        self.assertNotIn(b"private response", raw)
        self.assertEqual(self.app.config()["judge"]["key_status"], "file")
        self.assertEqual(Dashboard(self.root)._key("judge"), "saved-judge")

    @patch("memory_evals.providers.ollama.urlopen")
    def test_probe_rejects_invalid_output_and_does_not_retry(self, send):
        draft = dict(role="extractor", provider="ollama", model="fixture")
        send.return_value.__enter__.return_value = io.BytesIO(
            b'{"done":true,"message":{"content":"{}"}}'
        )
        self.assertFalse(self.app.probe(draft)["ok"])
        send.reset_mock()
        send.side_effect = TimeoutError("timed out")
        check = self.app.probe(draft)["checks"][0]
        send.assert_called_once()
        self.assertFalse(check["ok"])
        self.assertIn("30", check["message"])

    def test_reasoning_is_scoped_to_one_run_and_never_saved_with_credentials(self):
        from octop_memory.service import MemoryService

        from memory_evals.providers.config import resolve_model_spec

        draft = dict(
            role="extractor",
            provider="tencent-tokenhub",
            model="hy4",
            reasoning="high",
            api_key="offline-key",
        )
        os.environ["TOKENHUB_API_KEY"] = "offline-key"
        if not getattr(MemoryService, "supports_memory_reasoning", False):
            with self.assertRaises(ValueError):
                self.app.probe(draft)
            return
        stub = dict(
            choices=[
                dict(finish_reason="stop", message=dict(content='{"candidates":[]}'))
            ],
            usage=dict(
                prompt_tokens=7,
                completion_tokens=40,
                completion_tokens_details=dict(reasoning_tokens=32),
            ),
        )
        with patch(
            "memory_evals.providers.tencent.TencentTokenHubClient._request",
            return_value=stub,
        ) as send:
            check = self.app.probe(draft)["checks"][0]
        self.assertTrue(check["ok"])
        self.assertIn("32 tokens", check["message"])
        self.assertEqual(send.call_args.args[1]["thinking"], {"type": "enabled"})
        self.app.save(
            {"extractor": draft, "judge": dict(model="local", provider="ollama")}
        )
        restored = Dashboard(self.root)
        _, config = restored._env(["extractor"])
        self.assertEqual(
            resolve_model_spec("extractor", file_config=config).reasoning, "inherit"
        )
        self.assertNotIn(
            "reasoning", json.loads(restored.file.read_text())["extractor"]
        )
        self.assertNotIn("reasoning", restored.config()["judge"])
        self.assertNotIn("reasoning_modes", restored.config()["judge"])
        modes = restored.config()["extractor"]["reasoning_modes"]
        self.assertIn("high", modes)
        self.assertNotIn("low", modes)
        prepare_fixture(self.root)
        data = dict(action="replay", system="octop", dataset="locomo", limit=1)
        with (
            patch("memory_evals.dashboard.jobs.subprocess.Popen") as popen,
            patch("memory_evals.dashboard.jobs.threading.Thread"),
        ):
            with self.assertRaises(ValueError):
                restored.start(dict(data, reasoning="low"))
            popen.assert_not_called()
            for mode in ["high", "off", "provider_default", None]:
                job = restored.start(dict(data, reasoning=mode) if mode else data)
                args = popen.call_args.args[0]
                frozen = json.loads(
                    Path(args[args.index("--model-config") + 1]).read_text()
                )
                self.assertEqual(
                    resolve_model_spec("extractor", file_config=frozen).reasoning,
                    mode or "inherit",
                )
                self.assertEqual(job["reasoning"], mode or "inherit")
                self.assertNotIn("reasoning", restored.models["extractor"])
                restored.active.clear()
            job = restored.start(dict(data, system="full-context", reasoning="high"))
            self.assertNotIn("reasoning", job)
            args = popen.call_args.args[0]
            self.assertNotIn(
                "extractor",
                json.loads(Path(args[args.index("--model-config") + 1]).read_text()),
            )

    @patch("memory_evals.providers.tencent._connection")
    def test_probe_tokenhub_checks_judge_response(self, connect):
        draft = dict(role="judge", provider="tencent-tokenhub", model="hy4-flash")
        os.environ["TOKENHUB_API_KEY"] = "tokenhub-test"
        response = connect.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(
            dict(
                choices=[
                    dict(
                        finish_reason="stop",
                        message=dict(
                            content=json.dumps(
                                dict(
                                    supported=True, quote="amber", reason="exact match"
                                )
                            )
                        ),
                    )
                ]
            )
        ).encode()
        self.assertTrue(self.app.probe(draft)["ok"])
        connect.assert_called_once_with(30)
        self.assertEqual(
            connect.return_value.request.call_args.kwargs["headers"]["Authorization"],
            "Bearer tokenhub-test",
        )
