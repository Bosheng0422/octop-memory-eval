"""Offline checks for release installs and the PersonaMem bootstrap."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import octop_memory

from memory_evals.core.files import digest, dump
from memory_evals.systems.octop.adapter import _detect_octop_commit
from scripts import doctor
from scripts import prepare_personamem as pm


class EnvironmentTests(unittest.TestCase):
    def test_doctor_rejects_stale_install_even_if_pip_metadata_agrees(self):
        with (
            patch.object(doctor, "distribution") as installed,
            self.assertRaisesRegex(SystemExit, "requirements.txt.*make setup"),
        ):
            installed.return_value.version = "0.0.0"
            installed.return_value.locate_file.return_value = octop_memory.__file__
            doctor.check_memory()

    def test_wheel_does_not_inherit_eval_repository_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()
            module = (
                root / ".venv/lib/python3.12/site-packages/octop_memory/__init__.py"
            )
            with (
                patch.object(octop_memory, "__file__", str(module)),
                patch("memory_evals.systems.octop.adapter.subprocess.run") as git,
            ):
                self.assertIsNone(_detect_octop_commit())
                git.assert_not_called()

    def test_doctor_rejects_shadowed_package(self):
        with (
            patch.object(
                octop_memory, "__file__", "/checkout/src/octop_memory/__init__.py"
            ),
            self.assertRaisesRegex(SystemExit, "outside its installed package"),
        ):
            doctor.check_memory()

    def test_bad_download_is_not_published_and_existing_raw_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "questions_32k.csv"
            with patch.object(pm, "urlopen", return_value=io.BytesIO(b"bad")) as fetch:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    pm.ensure_source(target, pm.FILES[target.name])
                self.assertFalse(target.exists())
                target.write_bytes(b"local data")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    pm.ensure_source(target, pm.FILES[target.name])
                self.assertEqual(target.read_bytes(), b"local data")
                fetch.assert_called_once()

    def test_reuse_verified_prepared_data_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            datasets = Path(tmp)
            folder = datasets / "prepared/personamem"
            folder.mkdir(parents=True)
            cases = folder / "cases.jsonl"
            cases.write_bytes(b"fixture")
            sha = digest(cases)
            dump(
                folder / "manifest.json",
                dict(
                    dataset="personamem",
                    mode="context",
                    subset="32k",
                    units=589,
                    sha256=sha,
                ),
            )
            with (
                patch.object(pm, "CASES_SHA256", sha),
                patch.object(pm, "urlopen") as fetch,
            ):
                pm.setup(datasets)
                cases.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "complete PersonaMem"):
                    pm.setup(datasets)
                self.assertEqual(cases.read_bytes(), b"changed")
                fetch.assert_not_called()
