"""Submit validated CLI commands with credentials scoped to the selected roles."""

import json
import os
import signal
import subprocess
import sys
import threading
from datetime import datetime
from importlib.metadata import version
from uuid import uuid4

from memory_evals.core.progress import MAX_WORKERS
from memory_evals.datasets.catalog import PROFILES
from memory_evals.providers.config import (
    ModelSpec,
    resolve_model_spec,
    validate_base_url,
)
from memory_evals.providers.reasoning import supported_modes
from memory_evals.runner.resume import read_header
from memory_evals.systems.octop.defaults import recall_limit

from .artifacts import committed_sessions, datasets, describe, run_folder
from .credentials import read_keys, save_keys, validated_key
from .probe import probe_models
from .tracking import Tracker

ROLES = ("extractor", "reader", "judge")


def key_name(role, provider):
    if provider == "tencent-tokenhub":
        return "TOKENHUB_API_KEY"
    return "EVAL_" + role.upper() + "_API_KEY"


def settings(role, data):
    provider = data["provider"]
    if provider not in ("ollama", "openai-compat", "tencent-tokenhub"):
        raise ValueError("请选择已支持的模型服务")
    name = data["model"].strip()
    if not name or len(name) > 180 or not name.isprintable():
        raise ValueError("模型名称不能为空或超过 180 字符")
    fields = dict(provider=provider, model=name)
    if provider == "openai-compat":
        fields["base_url"] = validate_base_url(
            (data.get("base_url") or "").strip(), role=role
        )
        heavy = (data.get("model_heavy") or "").strip()
        if role == "extractor" and heavy:
            if len(heavy) > 180 or not heavy.isprintable():
                raise ValueError("重模型名称无效或超过 180 字符")
            fields["model_heavy"] = heavy
    if role == "extractor" and provider == "ollama":
        fields["constrain_ids"] = bool(data.get("constrain_ids"))
    if provider != "ollama":
        fields["api_key_env"] = key_name(role, provider)
    ModelSpec(role=role, **fields)
    return fields


def run_extractor(connection, mode):
    """Apply a single run's override to a copy, never the stored connection."""
    if not isinstance(mode, str):
        raise ValueError("请选择有效的记忆提炼推理模式")
    config = dict(connection)
    if mode != "inherit":
        config["reasoning"] = mode
    ModelSpec(role="extractor", **config)
    return config


def _write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class Dashboard:
    def __init__(self, root):
        self.root = root
        self.folder = root / ".cache/eval-dashboard"
        self.file = self.folder / "models.json"
        self.key_file = root / ".eval-secrets" / "dashboard.json"
        self.lock = threading.RLock()
        self.process = None
        self.job = None
        if self.file.exists():
            data = json.loads(self.file.read_bytes())
        else:
            data = {}
        for role in ROLES:
            if role not in data:
                spec = resolve_model_spec(role)
                data[role] = (
                    vars(spec) if spec.provider != "noop" else vars(ModelSpec(role))
                )
        self.models = {role: settings(role, data[role]) for role in ROLES}
        self.keys = read_keys(self.key_file, self.models)

    def _draft_key(self, role, cfg, data):
        """An empty input reuses a saved key only for the same endpoint."""
        if cfg["provider"] == "ollama":
            return ""
        secret = validated_key(data.get("api_key", ""))
        if secret:
            return secret
        old = self.models[role]
        if not data.get("clear_key") and (cfg["provider"], cfg.get("base_url")) == (
            old["provider"],
            old.get("base_url"),
        ):
            return self.keys.get(role, "")
        return ""

    @staticmethod
    def _env_key(role, cfg):
        if cfg["provider"] == "ollama":
            return ""
        # A change of API host must never redirect an existing environment key.
        if cfg["provider"] == "openai-compat":
            url = os.environ.get(f"EVAL_{role.upper()}_BASE_URL", "").rstrip("/")
            if url != cfg["base_url"]:
                return ""
        return os.environ.get(cfg["api_key_env"], "")

    def _key(self, role):
        return self.keys.get(role) or self._env_key(role, self.models[role])

    @staticmethod
    def _require_key(cfg, secret):
        if (
            not secret
            and cfg["provider"] != "ollama"
            and not cfg.get("base_url", "").startswith("http://")
        ):
            raise ValueError(
                "未找到匹配的 API Key，请填写密钥或检查服务地址与环境变量。"
            )

    def probe(self, data):
        role = data["role"]
        if role not in ROLES:
            raise ValueError("请选择提炼、回答或裁判模型")
        cfg = settings(role, data)
        if role == "extractor":
            cfg = run_extractor(cfg, data.get("reasoning", "inherit"))
        with self.lock:
            secret = self._draft_key(role, cfg, data) or self._env_key(role, cfg)
        self._require_key(cfg, secret)
        # Network I/O must not block progress polling, saving or cancellation.
        return probe_models(role, cfg, secret)

    def config(self):
        with self.lock:
            return {
                role: {
                    **cfg,
                    **(
                        {"reasoning_modes": supported_modes(cfg)}
                        if role == "extractor"
                        else {}
                    ),
                    "key_storage": "file",
                    "key_status": (
                        "file"
                        if role in self.keys
                        else "env"
                        if self._key(role)
                        else ""
                    ),
                }
                for role, cfg in self.models.items()
            }

    def save(self, data):
        with self.lock:
            # Older clients send only extractor and judge. Preserve the reader.
            data = {"reader": self.models["reader"], **data}
            models = {role: settings(role, data[role]) for role in ROLES}
            keys = {}
            for role, cfg in models.items():
                secret = self._draft_key(role, cfg, data[role])
                if secret:
                    keys[role] = secret
            save_keys(self.key_file, models, keys)
            try:
                _write(self.file, models)
            except OSError:
                save_keys(self.key_file, self.models, self.keys)
                raise
            self.models, self.keys = models, keys
            return self.config()

    def status(self):
        with self.lock:
            if self.job is None:
                return None
            return dict(self.job)

    def _env(self, roles):
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("EVAL_EXTRACTOR_", "EVAL_JUDGE_", "EVAL_READER_"))
            and k != "TOKENHUB_API_KEY"
        }
        config = {}
        for role in roles:
            cfg = dict(self.models[role])
            if cfg["provider"] != "ollama":
                secret = self._key(role)
                self._require_key(cfg, secret)
                # Two TokenHub roles may use different stored credentials.
                cfg["api_key_env"] = f"EVAL_{role.upper()}_API_KEY"
                if secret:
                    env[cfg["api_key_env"]] = secret
            config[role] = cfg
        return env, config

    def _resume_request(self, data):
        folder = run_folder(self.root, data["source"])
        if folder.parent.name != "runs":
            raise ValueError("仅支持 Octop 组件回放续跑")
        header = read_header(folder)
        number = data["from_session"]
        saved = committed_sessions(folder)
        complete = (folder / "manifest.json").is_file()
        if type(number) is not int or not 1 <= number <= saved + int(not complete):
            raise ValueError("会话序号超出可恢复范围")
        mode = header["model"].get("reasoning", "inherit")
        model = ModelSpec(
            role="extractor", **run_extractor(self.models["extractor"], mode)
        ).to_manifest()
        if any(model.get(k) != v for k, v in header["model"].items()):
            raise ValueError("请先将提炼模型、服务地址和参数切换回源运行配置")
        return dict(
            action="replay",
            dataset=header["dataset"],
            reasoning=mode,
            system="octop",
            k=header["k"] if header["k_source"] == "explicit" else None,
            limit=header["limit_users"] or 0,
            checkpoints=True,
            source=data["source"],
            from_session=number,
            recall_mode=header["system"]["recall_mode"],
        )

    def start(self, data):
        with self.lock:
            if self.process is not None:
                raise ValueError("有任务正在执行，请等待完成或先停止")
            resume = data["action"] == "resume"
            if resume:
                data = self._resume_request(data)
            action = data["action"]
            roles = []
            job_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:5]
            if action == "score":
                run_id = data["source"]
                run = describe(self.root, run_id)
                upgrade = (
                    run["dataset"] == "personamem"
                    and run["status"] == "complete"
                    and not run.get("mcq_accuracy")
                )
                if (
                    run["qa"]
                    or (run["status"] != "replayed" and not upgrade)
                    or run["mode"] in ("trace", "task")
                ):
                    raise ValueError("只能给尚未判分的组件回放追加判分")
                folder = self.root / run_id
                if not upgrade and (folder / "scores.jsonl").exists():
                    raise ValueError("已有判分文件，请先核对原有结果")
                if any(
                    (folder / name).is_symlink()
                    for name in (
                        "scores.tmp",
                        "scores.jsonl",
                        "judge.jsonl",
                        "replay.jsonl",
                        "summary.json",
                    )
                ):
                    raise ValueError("不对符号链接文件执行判分")
                args = ["score"]
                key = run["dataset"]
                if upgrade:
                    args += ["--source", str(folder)]
                    run_id = f"runs/{key}-{job_id}"
                else:
                    roles = ["judge"]
            else:
                key = data["dataset"]
                selected = next(
                    (d for d in datasets(self.root) if d["key"] == key), None
                )
                if (
                    not selected
                    or not selected["ready"]
                    or PROFILES[key].mode == "task"
                ):
                    raise ValueError("数据集未就绪或仅支持准备任务")
                system = data["system"]
                if system not in ("octop", "no-memory", "full-context"):
                    raise ValueError("未知记忆系统")
                default_k = data.get("k") in (None, "")
                k = recall_limit() if default_k else int(data["k"])
                if (
                    type(data["limit"]) not in (int, str)
                    or not str(data["limit"]).isdecimal()
                ):
                    raise ValueError("评测单元数应为整数")
                limit = int(data["limit"])
                requested = data.get("workers", 1)
                if (
                    type(requested) not in (int, str)
                    or not str(requested).isdecimal()
                    or not 1 <= int(requested) <= MAX_WORKERS
                ):
                    raise ValueError(f"回放并发数应为 1 到 {MAX_WORKERS} 的整数")
                workers = min(int(requested), limit or selected["units"])
                if not 1 <= k <= 100 or not 0 <= limit <= selected["units"]:
                    raise ValueError("Top K 或评测单元数超出范围")
                if action not in ("run", "replay", "offline"):
                    raise ValueError("未知运行模式")
                if selected["mode"] == "trace" and action != "replay":
                    raise ValueError("此数据集仅可回放")
                if action == "offline" and selected["mode"] in (
                    "fact",
                    "context",
                    "mcq",
                ):
                    raise ValueError("此数据集需要模型判分")
                run_id = f"runs/{key}-{job_id}"
                args = [
                    "run",
                    key,
                    "--system",
                    system,
                    "--data",
                    str(self.root / "datasets/prepared" / key),
                ]
                if resume:
                    args += [
                        "--resume-from",
                        str(self.root / data["source"]),
                        "--from-session",
                        str(data["from_session"]),
                        "--recall-mode",
                        data["recall_mode"],
                    ]
                if not default_k:
                    args += ["--k", str(k)]
                if system == "octop":
                    roles.append("extractor")
                    if data.get("checkpoints"):
                        args.append("--checkpoints")
                if limit:
                    args += ["--users", str(limit)]
                args += ["--workers", str(workers)]
                if action == "replay":
                    args.append("--replay-only")
                elif action == "offline":
                    args.append("--offline-score")
                elif selected["mode"] != "trace":
                    roles.append("judge")
            if key == "personamem" and action in ("score", "run"):
                roles.append("reader")
                if data.get("mcq_only") and "judge" in roles:
                    roles.remove("judge")
                    args.append("--mcq-only")
            env, config = self._env(roles)
            if "extractor" in config:
                mode = data.get("reasoning", "inherit")
                config["extractor"] = run_extractor(config["extractor"], mode)
            env["MEMORY_EVAL_PROGRESS"] = "1"
            frozen = self.folder / "jobs" / f"{job_id}.json"
            _write(frozen, config)
            args += ["--model-config", str(frozen), "--out", str(self.root / run_id)]
            process = subprocess.Popen(
                [sys.executable, "-u", "-m", "memory_evals", *args],
                cwd=self.root,
                env=env,
                start_new_session=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
            )
            self.job = dict(
                id=job_id,
                run=run_id,
                dataset=key,
                action=action,
                status="running",
                system=run["system"] if action == "score" else system,
                k=k if action != "score" else run["k"],
                version=run.get("version")
                if action == "score"
                else (version("octop-memory") if system == "octop" else None),
                started=datetime.now().timestamp(),
                sessions=0,
                message="正在判分" if action == "score" else "正在准备数据",
                models={role: config[role]["model"] for role in config},
            )
            if action == "score":
                self.job["score_source"] = data["source"]
            if "extractor" in config and supported_modes(config["extractor"]):
                self.job["reasoning"] = mode
            if action != "score":
                self.job.update(
                    workers=workers,
                    dataset_units=selected["units"],
                    selected_units=limit or selected["units"],
                )
            if resume:
                self.job.update(
                    resume_session=data["from_session"], resume_source=data["source"]
                )
            self.process = process
            self.tracker = Tracker(self.root, self.job)
            threading.Thread(target=self._monitor, args=(process,), daemon=True).start()
            return self.status()

    def _monitor(self, process):
        last = ""
        with process.stdout as stream:
            for line in stream:
                with self.lock:
                    if not self.tracker.consume(line):
                        # Raw stdout/stderr may contain model payloads. Retain only
                        # the final line in memory to classify errors on exit.
                        last = line.strip()[:1024] or last
        code = process.wait()
        with self.lock:
            self.tracker.finish(code, last)
            self.process = None

    def cancel(self, job_id):
        with self.lock:
            if self.process is None or self.job["id"] != job_id:
                raise ValueError("任务已结束")
            self.job["status"] = "stopping"
            self.tracker.record("正在停止工作进程")
            self.terminate()
            return self.status()

    def terminate(self):
        """Stop the entire isolated job, including all spawned replay workers."""
        with self.lock:
            process = self.process
            if process is None or process.poll() is not None:
                return
            try:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGTERM)
                else:
                    process.terminate()
            except ProcessLookupError:
                pass
