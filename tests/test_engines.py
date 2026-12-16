"""Dashboard engine lifecycle tests. Never download packages or invoke a model."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memory_evals.core.files import dump
from memory_evals.dashboard import engines
from memory_evals.dashboard.jobs import Dashboard
from memory_evals.systems.octop.environment import environment
from tests.test_dashboard import prepare_fixture, request

DIGEST = "a" * 64
OTHER = "1.0.8" if engines.BUILTIN != "1.0.8" else "1.0.7"


def wheel(v, **changes):
    filename = f"octop_memory-{v}-py3-none-any.whl"
    item = dict(
        filename=filename,
        url=f"https://files.pythonhosted.org/packages/{filename}",
        packagetype="bdist_wheel",
        upload_time_iso_8601="2026-12-01T01:00:00Z",
        digests={"sha256": DIGEST},
        yanked=False,
    )
    return {**item, **changes}


class EngineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.app = Dashboard(self.root)
        self.manager = self.app.engines
        self.cfg = self.app.models["extractor"]
        self.mock_request = self.enterContext(patch.object(engines, "urlopen"))
        self.source({OTHER: [wheel(OTHER)]})

    def source(self, data):
        self.mock_request.return_value = io.BytesIO(
            json.dumps({"releases": data}).encode()
        )

    def test_stable_numeric_order_verified_wheels_only_and_offline_fallback(self):
        self.source(
            {
                "1.0.10": [wheel("1.0.10")],
                "1.0.9": [wheel("1.0.9")],
                "2.0.0rc1": [wheel("2.0.0rc1")],
                "1.1.0": [wheel("1.1.0", yanked=True)],
                "1.1.1": [
                    wheel(
                        "1.1.1",
                        url="https://untrusted.test/octop_memory-1.1.1-py3-none-any.whl",
                    )
                ],
                "1.1.2": [wheel("1.1.2", digests={"sha256": "bad"})],
                "1.1.3": [wheel("1.1.3", packagetype="sdist")],
            }
        )
        self.assertEqual(request(self.app, "/api/state")[0], 200)
        self.mock_request.assert_not_called()
        catalog = json.loads(request(self.app, "/api/versions")[1])
        self.assertEqual(
            [r["version"] for r in catalog["releases"]], ["1.0.10", "1.0.9"]
        )
        self.assertNotIn("url", catalog["releases"][0])
        self.assertEqual(self.manager.catalog(), catalog)
        self.mock_request.assert_called_once()
        self.mock_request.side_effect = TimeoutError()
        stale = json.loads(request(self.app, "/api/versions/check", {})[1])
        self.assertTrue(stale["warning"])
        self.assertEqual(stale["releases"], catalog["releases"])
        self.assertEqual(self.manager.installed(self.cfg)["default"], engines.BUILTIN)

    @patch("memory_evals.dashboard.engines.subprocess.run")
    def test_routes_reject_unknown_versions_paths_and_foreign_requests(self, run):
        path = "/api/versions/install"
        for value in (
            "../test",
            "-r other",
            "1.2.3;echo",
            "1.0.8+dev",
            "",
            False,
            None,
            ["1.0.8"],
            "99.99.99",
        ):
            self.assertEqual(request(self.app, path, {"version": value})[0], 400)
        self.assertEqual(
            request(self.app, path, {"version": OTHER}, origin="http://other.test")[0],
            403,
        )
        self.assertEqual(
            request(self.app, "/api/versions/default", {"version": OTHER})[0], 400
        )
        self.assertFalse(self.manager.path.exists())
        run.assert_not_called()

    @patch("memory_evals.dashboard.engines.subprocess.run")
    def test_install_rolls_back_private_failure_and_releases_lock(self, run):
        run.side_effect = subprocess.CalledProcessError(1, ["venv"], stderr=b"private")
        code, body = request(self.app, "/api/versions/install", dict(version=OTHER))
        self.assertEqual(code, 400)
        self.assertNotIn(b"private", body)
        self.assertFalse((self.manager.path / OTHER).exists())
        self.assertIsNone(self.manager.installing)
        self.manager.installing = "1.2.3"
        with self.assertRaisesRegex(ValueError, "正在安装"):
            self.manager.install(OTHER, self.cfg)
        self.assertEqual(self.manager.installing, "1.2.3")

    def test_install_and_dispatch_keep_version_and_secrets_isolated(self):
        prepare_fixture(self.root)
        folder = self.manager.path / OTHER
        python = engines._python(folder)
        capabilities = {"native_defaults": {"recall_limit": 8}, "reasoning_modes": []}

        def fake_process(cmd, **kwargs):
            self.assertNotIn("TOKENHUB_API_KEY", kwargs["env"])
            self.assertNotIn("PYTHONPATH", kwargs["env"])
            self.assertNotIn("PIP_EXTRA_INDEX_URL", kwargs["env"])
            if "venv" in cmd:
                python.parent.mkdir()
                python.touch()
            if "pip" in cmd:
                self.assertEqual(cmd[0], str(python))
                self.assertIn("--only-binary=:all:", cmd)
                self.assertEqual(cmd[-1], wheel(OTHER)["url"] + "#sha256=" + DIGEST)
            return subprocess.CompletedProcess(cmd, 0, json.dumps(capabilities))

        os.environ.update(
            TOKENHUB_API_KEY="hidden",
            PYTHONPATH="overlay",
            PIP_EXTRA_INDEX_URL="untrusted",
        )
        with patch.object(subprocess, "run", side_effect=fake_process) as run:
            body = dict(version=OTHER)
            code, info = request(self.app, "/api/versions/install", body)
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(info)["default"], engines.BUILTIN)
            self.assertEqual(request(self.app, "/api/versions/install", body)[0], 200)
            self.assertEqual(run.call_count, 3)
            self.assertEqual(request(self.app, "/api/versions/default", body)[0], 200)
            self.assertEqual(Dashboard(self.root).engines.default(), OTHER)
        self.assertIsNone(self.app.process)
        data = dict(system="octop", action="replay", limit=1, dataset="locomo")
        with (
            patch.object(subprocess, "Popen") as create,
            patch("memory_evals.dashboard.jobs.threading.Thread"),
        ):
            with self.assertRaisesRegex(ValueError, "推理模式"):
                self.app.start(dict(data, reasoning="high"))
            create.assert_not_called()
            job = self.app.start(data)
            self.assertEqual((job["version"], job["k"]), (OTHER, 8))
            self.assertEqual(create.call_args.args[0][0], str(python))
            env = create.call_args.kwargs["env"]
            self.assertNotIn("PYTHONPATH", env)
            self.assertEqual(env["MEMORY_EVAL_EXPECTED_VERSION"], OTHER)
            self.assertEqual(env["MEMORY_EVAL_WHEEL_SHA256"], DIGEST)
            self.assertNotIn("--k", create.call_args.args[0])
            self.app.process = None
            job = self.app.start(dict(data, version=engines.BUILTIN))
            self.assertEqual(job["version"], engines.BUILTIN)
            self.assertEqual(create.call_args.args[0][0], sys.executable)
            self.assertEqual(create.call_args.kwargs["env"]["PYTHONPATH"], "overlay")
            self.assertEqual(self.manager.default(), OTHER)

    def test_resume_uses_original_version_even_if_client_overrides_it(self):
        folder = self.root / "runs" / "old"
        folder.mkdir(parents=True)
        (folder / "replay.jsonl").touch()
        dump(
            folder / "resume.json",
            dict(
                version=1,
                system=dict(name="octop", octop_memory=OTHER, recall_mode="recall"),
                dataset="locomo",
                model={},
                k=5,
                k_source="octop-memory",
                limit_users=1,
            ),
        )
        prepare_fixture(self.root)
        with patch.object(subprocess, "Popen") as create:
            with self.assertRaisesRegex(ValueError, OTHER):
                self.app.start(
                    dict(
                        action="resume",
                        source="runs/old",
                        from_session=1,
                        version=engines.BUILTIN,
                    )
                )
            create.assert_not_called()

    def test_real_worker_version_mismatch_fails_before_replay(self):
        self.assertEqual(environment()["packages"]["octop-memory"], engines.BUILTIN)
        os.environ["MEMORY_EVAL_EXPECTED_VERSION"] = OTHER
        with self.assertRaisesRegex(ValueError, "实际加载"):
            environment()
