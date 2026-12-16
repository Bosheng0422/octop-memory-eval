"""Manage separately installed octop-memory wheels without changing the server."""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from functools import lru_cache
from http.client import HTTPException
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from memory_evals.core.files import dump
from memory_evals.providers.reasoning import supported_modes
from memory_evals.systems.octop.defaults import native_defaults
from memory_evals.systems.octop.environment import environment

INDEX = "https://pypi.org/pypi/octop-memory/json"
RELEASE = re.compile(r"[0-9]{1,6}\.[0-9]{1,6}\.[0-9]{1,6}")
SHA256 = re.compile("[a-f0-9]{64}")
BUILTIN = version("octop-memory")


def releases():
    """Accept only stable universal wheels of this package from PyPI."""
    with urlopen(INDEX, timeout=10) as response:
        files = json.load(response)["releases"]
    found = {}
    for number, artifacts in files.items():
        if not RELEASE.fullmatch(number):
            continue
        filename = f"octop_memory-{number}-py3-none-any.whl"
        for f in artifacts:
            url = urlsplit(f["url"])
            digest = f["digests"]["sha256"]
            if (
                f["packagetype"] == "bdist_wheel"
                and not f["yanked"]
                and f["filename"] == filename
                and url.scheme == "https"
                and url.netloc == "files.pythonhosted.org"
                and url.path.endswith("/" + filename)
                and not url.query
                and not url.fragment
                and SHA256.fullmatch(digest)
            ):
                found[number] = dict(
                    version=number,
                    date=f["upload_time_iso_8601"][:10],
                    python=f.get("requires_python"),
                    sha256=digest,
                    url=f["url"],
                )
                break
    if not found:
        raise ValueError("未找到可安装的正式版")
    return dict(
        sorted(
            found.items(),
            key=lambda pair: tuple(map(int, pair[0].split("."))),
            reverse=True,
        )
    )


def _python(folder):
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _clean_env():
    # Do not pass model credentials, pip configuration or a wheel overlay to pip.
    keep = (
        "PATH",
        "HOME",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "LANG",
        "SSL_CERT_FILE",
        "HTTPS_PROXY",
        "NO_PROXY",
        "https_proxy",
        "no_proxy",
    )
    return {
        **{k: os.environ[k] for k in keep if k in os.environ},
        "PIP_CONFIG_FILE": os.devnull,
    }


def worker_env(env, engine, python):
    child = dict(env)
    child.pop("MEMORY_EVAL_WHEEL_SHA256", None)
    child["MEMORY_EVAL_EXPECTED_VERSION"] = engine["version"]
    if engine["source"] == "pypi":
        child.pop("PYTHONHOME", None)
        child.pop("PYTHONPATH", None)
        child["PYTHONNOUSERSITE"] = "1"
        child["VIRTUAL_ENV"] = str(python.parent.parent)
        child["PATH"] = str(python.parent) + os.pathsep + child.get("PATH", os.defpath)
        child["MEMORY_EVAL_WHEEL_SHA256"] = engine["sha256"]
    return child


def _info(cfg):
    return dict(native_defaults=native_defaults(), reasoning_modes=supported_modes(cfg))


@lru_cache(maxsize=64)
def _probe(python, number, sha256, provider, model, heavy):
    """Import the adapter inside the target interpreter, without calling a model."""
    engine = dict(source="pypi", version=number, sha256=sha256)
    try:
        check = subprocess.run(
            [str(python), "-m", "memory_evals.dashboard.engines"],
            input=json.dumps(dict(provider=provider, model=model, model_heavy=heavy)),
            env=worker_env(_clean_env(), engine, python),
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )
        return json.loads(check.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError(
            f"v{number} 无法加载当前评测适配器，请检查环境或换用其他版本"
        ) from exc


class Engines:
    def __init__(self, folder):
        self.folder = folder
        self.path = folder / "engines"
        self.preference = folder / "default-version.json"
        self.lock = threading.Lock()
        self.index_lock = threading.Lock()
        self.installing = None
        self.index = {}
        self.checked = 0
        self.attempt = 0
        self.warning = ""

    def catalog(self, refresh=False):
        with self.index_lock:
            now = time.time()
            if refresh or now - self.attempt > (60 if self.warning else 3600):
                self.attempt = now
                try:
                    self.index = releases()
                    self.checked = now
                    self.warning = ""
                except (
                    OSError,
                    HTTPException,
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                ):
                    self.warning = "PyPI 暂时不可用。仍可使用已安装的版本。"
            return dict(
                releases=[
                    {k: v for k, v in item.items() if k != "url"}
                    for item in self.index.values()
                ],
                checked=self.checked,
                warning=self.warning,
                installing=self.installing,
            )

    def resolve(self, number, cfg):
        if number == BUILTIN:
            return dict(version=BUILTIN, source="builtin", **_info(cfg)), Path(
                sys.executable
            )
        if not isinstance(number, str) or not RELEASE.fullmatch(number):
            raise ValueError("无效的 octop-memory 版本号")
        folder = self.path / number
        python = _python(folder)
        marker = folder / "ready.json"
        if (
            self.path.is_symlink()
            or folder.is_symlink()
            or marker.is_symlink()
            or not marker.is_file()
            or not python.is_file()
        ):
            raise ValueError(f"请先在版本管理中安装 octop-memory {number}")
        metadata = json.loads(marker.read_bytes())
        digest = metadata["sha256"]
        if metadata["version"] != number or not SHA256.fullmatch(digest):
            raise ValueError("安装记录无效")
        info = _probe(
            python,
            number,
            digest,
            cfg["provider"],
            cfg["model"],
            cfg.get("model_heavy"),
        )
        return dict(version=number, source="pypi", sha256=digest, **info), python

    def default(self):
        if self.preference.is_file():
            try:
                saved = json.loads(self.preference.read_bytes())["version"]
                if isinstance(saved, str) and (
                    saved == BUILTIN or RELEASE.fullmatch(saved)
                ):
                    return saved
            except (OSError, ValueError, TypeError, KeyError):
                pass
        return BUILTIN

    def installed(self, cfg):
        engines = [self.resolve(BUILTIN, cfg)[0]]
        issues = []
        if self.path.is_dir() and not self.path.is_symlink():
            for path in sorted(self.path.iterdir()):
                if (
                    path.name == BUILTIN
                    or not RELEASE.fullmatch(path.name)
                    or not (path / "ready.json").is_file()
                ):
                    continue
                try:
                    engines.append(self.resolve(path.name, cfg)[0])
                except (ValueError, OSError, KeyError, TypeError):
                    issues.append(path.name)
        preferred = self.default()
        if preferred not in {e["version"] for e in engines}:
            preferred = BUILTIN
        return dict(default=preferred, installed=engines, unavailable=issues)

    def set_default(self, number, cfg):
        self.resolve(number, cfg)
        with self.lock:
            self.folder.mkdir(exist_ok=True, parents=True)
            tmp = self.preference.with_suffix(".tmp")
            dump(tmp, dict(version=number))
            tmp.replace(self.preference)

    def install(self, number, cfg):
        if not isinstance(number, str) or not RELEASE.fullmatch(number):
            raise ValueError("请选择有效的 PyPI 正式版本")
        if number == BUILTIN:
            return
        with self.lock:
            if self.installing:
                raise ValueError("已有版本正在安装，请稍后再试")
            self.installing = number
        try:
            if self.path.is_symlink() or self.folder.is_symlink():
                raise ValueError("安装目录不能是符号链接")
            folder = self.path / number
            if folder.exists():
                self.resolve(number, cfg)
                return
            self.catalog()
            release = self.index.get(number)
            if not release or self.warning:
                raise ValueError("无法核实该版本的 PyPI 发布记录，请检查更新后重试")
            folder.mkdir(parents=True, mode=0o700)
            try:
                self._install_wheel(folder, release, cfg)
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)
                raise
        finally:
            with self.lock:
                self.installing = None

    def _install_wheel(self, folder, release, cfg):
        python = _python(folder)
        number = release["version"]
        digest = release["sha256"]
        try:
            for command in (
                [sys.executable, "-I", "-m", "venv", str(folder)],
                [
                    str(python),
                    "-I",
                    "-m",
                    "pip",
                    "--isolated",
                    "--disable-pip-version-check",
                    "install",
                    "--no-input",
                    "--only-binary=:all:",
                    "--retries",
                    "1",
                    "--timeout",
                    "20",
                    "--index-url",
                    "https://pypi.org/simple",
                    f"{release['url']}#sha256={digest}",
                ],
            ):
                subprocess.run(
                    command,
                    env=_clean_env(),
                    capture_output=True,
                    check=True,
                    timeout=120,
                )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("创建虚拟环境或下载 wheel 超时，请重试") from exc
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(
                "安装失败，请检查网络、磁盘空间及 Python 版本要求"
            ) from exc
        _probe(
            python,
            number,
            digest,
            cfg["provider"],
            cfg["model"],
            cfg.get("model_heavy"),
        )
        # Only completed, successfully imported environments become selectable.
        dump(folder / "ready.tmp", dict(version=number, sha256=digest))
        (folder / "ready.tmp").replace(folder / "ready.json")


if __name__ == "__main__":
    from memory_evals.providers.factory import build_client  # noqa: F401
    from memory_evals.systems.octop.adapter import OctopMemorySystem  # noqa: F401

    environment()
    print(json.dumps(_info(json.load(sys.stdin))))
