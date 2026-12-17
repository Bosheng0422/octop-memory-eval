"""Translate numeric worker events into the dashboard's view and local audit log."""

import json
import os
import re
import time
from datetime import datetime
from tempfile import NamedTemporaryFile

from memory_evals.core.progress import PREFIX

ACTIONS = {
    "run": "回放并判分",
    "offline": "回放并离线判分",
    "replay": "仅回放与召回",
    "score": "复用回放并追加判分",
}


def failure(line, code):
    """Log only known categories. Exceptions can contain prompts, URLs and keys."""
    match = re.search(r"\bHTTP(?: Error)? (\d{3})\b", line)
    if match:
        status = match[1]
        hint = {
            "401": "鉴权失败，请检查对应模型的密钥",
            "403": "模型访问被拒绝",
            "404": "接口或模型不存在",
            "429": "请求限流或额度不足",
        }.get(status, "模型服务异常")
        return f"HTTP {status} · {hint}"
    for marker, hint in (
        ("实际加载的 octop-memory", "加载版本不一致，请在版本管理中核对安装环境"),
        ("记忆库未从选定", "记忆库未从选定的独立环境加载，请核对安装环境"),
        ("resume configuration", "续跑配置不一致，请检查数据、提炼模型与 Octop 版本"),
        ("resume checkpoint", "会话恢复点缺失或校验失败，请选择更早的会话"),
        ("resume session", "会话序号或原始记录与数据集不匹配"),
        ("resume unavailable", "缺少连续的会话恢复记录，请选择更早的会话"),
        ("timed out", "模型请求超时"),
        ("timeout", "模型请求超时"),
        ("modified", "数据文件校验失败"),
        ("permission", "文件权限不足"),
        ("no space", "磁盘空间不足"),
        ("refused", "服务拒绝连接"),
        ("token limit", "模型输出达到长度限制"),
        ("tokenhub requires", "未配置 TokenHub 密钥"),
        ("personal token plan", "请使用标准 TokenHub 密钥"),
        ("personamem label", "题目标签缺失或冲突，请核对原始 questions_32k.csv"),
        ("incomplete replay", "回放不完整"),
        ("extraction failed", "记忆提炼失败"),
        ("json", "模型响应或数据的 JSON 格式无效"),
    ):
        if marker in line.lower():
            return hint
    return f"工作进程退出，退出码 {code}。请检查当前阶段的配置和服务状态。"


def tail(path, limit=160):
    if path.is_symlink() or not path.is_file():
        return []
    with path.open("rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size - 96 * 1024))
        if f.tell():
            f.readline()
        return f.read().decode("utf-8", errors="replace").splitlines()[-limit:]


class Tracker:
    def __init__(self, root, job):
        self.job = job
        self.folder = root / job["run"]
        self.buffer = []
        self.session_calls = {}
        self.inflight = 0
        self.worker_unit = None
        self.last_write = 0
        job.update(
            phase="prepare",
            units_done=0,
            active_units=[],
            total={},
            turns=0,
            extracted=0,
            extraction_failed=0,
            truncated=0,
            reasoning_exhausted=0,
            budget_recovered=0,
            split_recovered=0,
            parse_errors=0,
            episode_failures=0,
            page_failures=0,
            recalled=0,
            scored=0,
            evaluated=0,
            valid=0,
            invalid=0,
            calls=0,
            waiting=False,
            recent=[],
            updated=job["started"],
        )
        self.record(
            "读取已有回放，统计题数"
            if job["action"] == "score"
            else "启动工作进程，准备读取数据",
            force=True,
        )

    def record(self, message, phase=None, force=False):
        job = self.job
        now = time.time()
        if phase and phase != job["phase"]:
            job.update(phase=phase, waiting=False)
        if self.worker_unit is not None:
            message = f"单元 {self.worker_unit} · {message}"
        if job.get("workers", 1) > 1 or job.get("score_workers", 1) > 1:
            job["waiting"] = self.inflight > 0
        job.update(message=message, updated=now)
        stamp = datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M:%S")
        line = f"{stamp}  {ACTIONS[job['action']]}  {message}"
        job["recent"] = [*job["recent"][-5:], line]
        self.buffer.append(line)
        try:
            print(f"[{job['id']}] {line}", flush=True)
        except OSError:
            pass
        # The runner owns mkdir(exist_ok=False). Buffer early events until then.
        if not self.folder.is_dir():
            if job["status"] in {"failed", "cancelled"}:
                self.folder.mkdir(parents=True, exist_ok=True)
            else:
                return
        log = self.folder / "progress.log"
        if (
            self.folder.is_symlink()
            or self.folder.parent.is_symlink()
            or log.is_symlink()
        ):
            job["log_error"] = True
            return
        try:
            with log.open("a", encoding="utf-8") as f:
                f.write("\n".join(self.buffer) + "\n")
            self.buffer.clear()
            if force or now - self.last_write >= 1:
                with NamedTemporaryFile(
                    mode="w", dir=self.folder, delete=False, encoding="utf-8"
                ) as f:
                    json.dump(job, f, ensure_ascii=False)
                os.replace(f.name, self.folder / "progress.json")
                self.last_write = now
        except OSError:
            job["log_error"] = True
            self.buffer.clear()

    def consume(self, line):
        if not line.startswith(PREFIX):
            return False
        try:
            event, values = json.loads(line[len(PREFIX) :])
            if (
                isinstance(event, str)
                and isinstance(values, dict)
                and all(type(x) is int and x >= 0 for x in values.values())
            ):
                self.worker_unit = values.get("worker_unit")
                try:
                    self.event(event, values)
                finally:
                    self.worker_unit = None
        except (ValueError, TypeError, KeyError, IndexError):
            pass
        return True

    def event(self, event, x):
        j = self.job
        total = j["total"]
        s = x.get("worker_session", j.get("session", 0))
        n = total.get("sessions", "—")
        q = total.get("queries", "—")
        if event == "planning":
            self.record("统计所选单元的会话、消息与题目", force=True)
        elif event in ("plan", "scoring"):
            j["total"] = {k: x[k] for k in ("units", "sessions", "turns", "queries")}
            counts = f"{x['units']} 个单元 · {x['sessions']} 场会话 · {x['turns']} 条消息 · {x['queries']} 道题"
            if event == "scoring":
                j.update(
                    score_workers=x.get("workers", 1),
                    extracted=x["sessions"],
                    units_done=x["units"],
                    sessions=x["sessions"],
                    turns=x["turns"],
                    recalled=x["queries"],
                )
                self.record("开始判分 · " + counts, "grade", True)
            else:
                self.record("本次范围 · " + counts, force=True)
        elif event == "verify":
            self.record("校验数据文件与来源哈希")
        elif event == "unit":
            j["unit"] = x["unit"]
            j["active_units"] = sorted([*j["active_units"], x["unit"]])
            self.record(
                f"初始化第 {x['unit']} / {total['units']} 个单元的记忆库", "extract"
            )
        elif event == "unit_done":
            j["units_done"] += 1
            j["active_units"] = [u for u in j["active_units"] if u != x["unit"]]
            self.session_calls.pop(x["unit"], None)
            self.record(f"单元已完成 {j['units_done']} / {total['units']}", force=True)
        elif event == "committed":
            j["sessions"] = x["sessions"]
        elif event == "reused":
            j.update(
                sessions=x["sessions"],
                session=x["sessions"],
                extracted=x["sessions"],
                turns=x["turns"],
                recalled=x["recalled"],
                reused=j.get("reused", 0) + 1,
            )
            j["extraction_failed"] += x.get("failed", 0)
            for name in (
                "truncated",
                "reasoning_exhausted",
                "budget_recovered",
                "split_recovered",
                "parse_errors",
                "episode_failures",
                "page_failures",
            ):
                j[name] += x.get(name, 0)
            self.record(
                f"第 {x['sessions']} / {n} 场 · 已校验并复用历史记录", "extract"
            )
        elif event == "restored":
            self.record(
                f"已恢复第 {x['session']} 场结束时的记忆库，从下一场继续",
                "extract",
                True,
            )
        elif event == "ingest":
            self.session_calls[self.worker_unit] = 0
            j.update(
                session=x["session"],
                session_messages=x["messages"],
                session_started=time.time(),
                session_calls=0,
            )
            self.record(
                f"第 {x['session']} / {n} 场 · 写入 {x['messages']} 条消息", "extract"
            )
        elif event == "extract":
            self.record(f"第 {s} / {n} 场 · 已捕获原始消息，开始提炼与晋升", "extract")
        elif event == "request":
            self.inflight += 1
            j["calls"] += 1
            j["waiting"] = True
            if j["phase"] == "grade":
                if self.worker_unit is not None:
                    self.record(f"等待判分请求返回 · 当前 {self.inflight} 个请求")
                    return
                target = (
                    f"第 {j['evaluated'] + 1} / {q} 题"
                    if j.get("in_question")
                    else f"第 {j['scored'] + 1} / {n} 场证据"
                )
                self.record(
                    target
                    + (
                        " · 等待回答模型返回"
                        if j.get("reading")
                        else " · 等待裁判模型返回"
                    )
                )
            else:
                j["session_calls"] = self.session_calls.get(self.worker_unit, 0) + 1
                self.session_calls[self.worker_unit] = j["session_calls"]
                self.record(
                    f"第 {s} / {n} 场 · 等待提炼模型返回，本场第 {j['session_calls']} 次调用"
                    + (
                        f" · 输出上限 {x['max_tokens']} tokens"
                        if x.get("max_tokens")
                        else ""
                    )
                )
        elif event == "response":
            self.inflight = max(0, self.inflight - 1)
            j["waiting"] = self.inflight > 0
            result = (
                "输出被截断"
                if x.get("truncated")
                else ("调用失败" if x.get("error") else "模型已响应")
            )
            if x.get("completion_tokens") is not None:
                result += f" · 输出 {x['completion_tokens']} tokens"
            if x.get("reasoning_tokens") is not None:
                result += f" · 其中推理 {x['reasoning_tokens']} tokens"
            self.record(f"{result} · 耗时 {x['ms'] / 1000:.1f} 秒")
        elif event == "extracted":
            j["extracted"] = j["extracted"] + 1 if self.worker_unit else s
            j["extraction_failed"] += x.get("failed", 0)
            for name in (
                "truncated",
                "reasoning_exhausted",
                "budget_recovered",
                "split_recovered",
                "parse_errors",
                "episode_failures",
                "page_failures",
            ):
                j[name] += x.get(name, 0)
            warnings = " ".join(
                label
                for key, label in (
                    ("failed", "候选提炼失败，保留原始事件"),
                    (
                        "truncated",
                        "推理耗尽输出预算，已停止该阶段重试"
                        if x.get("reasoning_exhausted")
                        else "截断后拆分提炼成功"
                        if x.get("split_recovered")
                        else "提高预算后提炼成功"
                        if x.get("budget_recovered")
                        else "输出截断",
                    ),
                    ("parse_errors", "解析异常"),
                    ("episode_failures", "情节提炼失败"),
                    ("page_failures", "页面生成失败"),
                )
                if x.get(key)
            )
            self.record(
                f"第 {s} / {n} 场 · 候选 {x['candidates']}，原子新增或更新 {x['atoms']}，情节 {x['episodes']}"
                + (" · " + warnings if warnings else "")
            )
        elif event == "checkpoint":
            self.record(f"第 {s} 场 · 保存提问前快照", "recall")
        elif event == "recall":
            self.record(f"第 {x['question']} / {q} 题 · 正在召回上下文", "recall")
        elif event == "recalled":
            j["recalled"] = j["recalled"] + 1 if self.worker_unit else x["recalled"]
            self.record(
                f"第 {x['recalled']} / {q} 题 · 召回 {x['hits']} 个片段", "recall"
            )
        elif event == "flushed":
            if self.worker_unit:
                j["turns"] += x["messages"]
            else:
                j.update(sessions=x["sessions"], turns=x["turns"])
            self.record(
                ("已回放" if self.worker_unit else "已写入")
                + f"第 {s} / {n} 场 · 累计处理 {j['turns']} 条消息",
                force=not self.worker_unit,
            )
        elif event == "replayed":
            j.update(sessions=n, units_done=total["units"], active_units=[])
            self.record(f"已保存全部 {n} 场回放与 {q} 道题的召回结果", "recall", True)
        elif event == "storage":
            j["in_question"] = False
            self.record(f"第 {x['index']} / {n} 场 · 核对存储证据", "grade")
        elif event == "question":
            j["in_question"] = True
            self.record(
                "检查召回与上下文"
                if self.worker_unit is not None
                else f"第 {j['evaluated'] + 1} / {q} 题 · 检查召回与上下文",
                "grade",
            )
        elif event in ("reading", "answered"):
            j["reading"] = event == "reading"
        elif event == "evaluated":
            j["evaluated"] += 1
            j["valid"] += x["valid"]
            j["invalid"] += x["invalid"]
            j["in_question"] = False
            label = "有效" if x["valid"] else "无效" if x["invalid"] else "不适用"
            self.record(f"已处理 {j['evaluated']} / {q} 题 · {label}")
        elif event == "scored":
            j["scored"] = x["scored"]
        elif event == "summary":
            self.record("汇总各项指标并写入报告", "summary", True)

    def finish(self, code, last):
        j = self.job
        self.inflight = 0
        j.update(ended=time.time(), waiting=False, active_units=[])
        if j["status"] == "stopping":
            j["status"] = "cancelled"
            message = "已停止，保留已写入的文件"
        elif code:
            j["status"] = "failed"
            message = failure(last, code)
        else:
            j["status"] = "done"
            message = (
                "回放与召回已完成"
                if j["action"] == "replay"
                else f"报告已生成 · 已处理 {j['evaluated']} 题，其中有效 {j['valid']} 题"
            )
        if j["extraction_failed"]:
            message += f" · 其中 {j['extraction_failed']} 场候选提炼失败"
        self.record(message, force=True)
