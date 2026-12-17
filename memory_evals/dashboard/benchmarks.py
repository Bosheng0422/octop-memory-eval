"""Read-only version comparisons, with optional local baseline bookmarks."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import artifacts

OUTCOMES = {
    "mcq_accuracy": ("Correct", {"Correct", "Incorrect", "unparsed"}),
    "accuracy": ("Correct", {"Correct", "Omission", "Hallucination"}),
    "support": ("supported", {"supported", "unsupported"}),
    "hit": ("hit", {"hit", "miss"}),
}
LABELS = {
    "mcq_accuracy": "四选一准确率",
    "accuracy": "回答正确率",
    "support": "上下文充分率",
    "hit": "召回命中率",
    "success": "提炼成功率",
}


def _fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _rate(n, d):
    return n / d if n is not None and d else None


def _primary(run):
    if run["qa"]:
        grades = run["grades"]
        return "accuracy", grades.get("Correct", 0), sum(grades.values()), 0
    if run["mode"] == "trace":
        ex = run.get("extraction") or {}
        return "success", ex.get("succeeded"), ex.get("attempted"), 0
    if run.get("mcq_accuracy") or run["mode"] == "mcq":
        metric = run.get("mcq_accuracy") or {}
        return "mcq_accuracy", metric.get("hits"), metric.get("total"), 0
    support = run["support"]
    key = (
        "support"
        if run["mode"] == "context" or support.get("total") or support.get("invalid")
        else "hit"
    )
    metric = run[key]
    return key, metric.get("hits"), metric.get("total"), metric.get("invalid", 0)


def _model(spec):
    return tuple(
        (spec or {}).get(k)
        for k in (
            "provider",
            "model",
            "model_heavy",
            "endpoint_id",
            "temperature",
            "max_tokens",
            "constrain_ids",
            "reasoning",
        )
    )


def _scope(root, folder, run, meta, source):
    """Never infer old sample membership from a run's requested limit alone."""
    if run["qa"]:
        return (
            [
                u.get("uuid") or str(u["index"])
                for u in meta.get("users", [])
                if run["status"] == "complete"
                or any(
                    s.get("atom_count") is not None or s.get("status") == "complete"
                    for s in u.get("sessions", [])
                )
            ],
            meta.get("dataset_units"),
            False,
        )
    ids = meta.get("unit_ids")
    if ids is None:
        try:
            ids = artifacts.unit_ids(folder / "replay.jsonl", run.get("sessions"))
        except (KeyError, OSError, ValueError):
            ids = []
    total = meta.get("dataset_units") or run.get("dataset_units")
    prefix = meta.get("unit_selection") == "prefix"
    if source and ids and not prefix and run["dataset"] in artifacts.PROFILES:
        prepared = root / "datasets/prepared" / run["dataset"]
        try:
            manifest = artifacts.read(prepared / "manifest.json")
            if manifest.get("sha256") == source and manifest.get(
                "history_sha256"
            ) == meta.get("history_sha256"):
                total = manifest["units"]
                prefix = artifacts.unit_ids(prepared / "cases.jsonl", len(ids)) == ids
        except (OSError, KeyError, ValueError):
            pass
    return ids, total, prefix


def _record(root, run):
    folder = artifacts.run_folder(root, run["id"])
    qa = run["qa"]
    if run.get("partial"):
        header = folder / "resume.json"
        meta = artifacts.read(header) if header.is_file() else {}
    else:
        meta = artifacts.read(folder / "manifest.json")
    cfg = meta.get("config", {}) if qa else meta
    system = meta.get("system", {})
    summary = {}
    if not qa and not run.get("partial") and (folder / "summary.json").is_file():
        summary = artifacts.read(folder / "summary.json")
    workload = meta.get("workload", {})
    units = (
        len(meta.get("users", []))
        if qa
        else workload.get("units", summary.get("users", meta.get("limit_users")))
    )
    source = cfg.get("data_sha256" if qa else "sha256")
    ids, dataset_units, prefix = _scope(root, folder, run, meta, source)
    planned_units = run.get("planned_units")
    if qa and run["status"] != "complete":
        planned_units = units
    if units is None or run.get("partial") or planned_units:
        units = len(ids) or None
    metric, hits, total, invalid = _primary(run)
    version = run.get("version")
    native = run.get("native_defaults") or {}
    k = native.get("recall_limit") if qa else run.get("k")
    derived = (
        "续跑"
        if meta.get("resumed_from")
        else "重查召回"
        if meta.get("recalled_from")
        else "迁移记录"
        if meta.get("migration")
        else None
    )
    score = _rate(hits, total) if run["status"] == "complete" else None
    full = bool(
        version
        and source
        and ids
        and len(ids) == units
        and run.get("extractor")
        and score is not None
        and not derived
        and (
            qa
            or run["mode"] == "trace"
            or (
                (folder / "scores.jsonl").is_file()
                and not (folder / "scores.jsonl").is_symlink()
            )
        )
    )
    group = run["dataset"] + (
        "/qa" if qa else "/mcq" if metric == "mcq_accuracy" else "/component"
    )
    stats = summary.get("storage", {})
    ex = run.get("extraction") or {}
    usage = run.get("extractor_usage") or {}
    decisions = stats.get("decisions", {})
    candidates = ex.get("candidates", stats.get("candidates"))
    promoted = ex.get("promoted", decisions.get("promote", 0) if stats else None)
    conflicts = ex.get("conflicts", decisions.get("conflict", 0) if stats else None)
    values = dict(
        success=_rate(ex.get("succeeded"), ex.get("attempted")),
        truncated=_rate(ex.get("truncated"), ex.get("attempted")),
        candidates=candidates,
        promoted=promoted,
        conflicts=conflicts,
        promotion=_rate(promoted, candidates),
        conflict=_rate(conflicts, candidates),
        atoms=stats.get("active_atoms"),
        coverage=summary.get("recall", {}).get("coverage", {}).get("rate"),
        hit=run.get("hit", {}).get("rate"),
        mcq_accuracy=score if metric == "mcq_accuracy" else None,
        support=run.get("support", {}).get("rate"),
        invalid=invalid
        if metric == "support" and run["status"] == "complete"
        else None,
        tokens=usage.get("total_tokens")
        if not usage.get("usage_missing_calls")
        else None,
        calls=usage.get("calls"),
        p95=usage.get("p95_latency_ms"),
        request_ms=usage.get("total_latency_ms"),
        reasoning_tokens=usage.get("reasoning_tokens")
        if usage.get("reasoning_reported_calls") == usage.get("calls")
        else None,
        reasoning_exhausted=ex.get("reasoning_exhausted"),
    )
    if qa and run["status"] == "complete":
        values.update(
            accuracy=score,
            omissions=run["grades"].get("Omission"),
            hallucinations=run["grades"].get("Hallucination"),
        )
    record = {
        key: run.get(key)
        for key in (
            "id",
            "name",
            "dataset",
            "qa",
            "mode",
            "mtime",
            "status",
            "extractor",
            "judge",
            "reader",
            "sessions",
            "queries",
            "planned_sessions",
        )
    }
    record.update(
        version=version,
        group=group,
        reasoning=(
            meta.get("overrides", {}).get("reasoning")
            or run.get("reasoning")
            or ("inherit" if native.get("reasoning") else None)
        ),
        units=units,
        unit_ids=ids,
        dataset_units=dataset_units,
        unit_prefix=prefix,
        planned_units=planned_units,
        workers=meta.get("workers", run.get("workers")),
        history_source=meta.get("history_sha256"),
        k=k,
        derived=derived,
        metric=metric,
        label=LABELS[metric],
        hits=hits,
        total=total,
        invalid=invalid,
        score=score,
        eligible=full,
        stats=values,
        k_source=meta.get("k_source"),
        recall_mode=system.get("recall_mode"),
        can_repeat=bool(
            not qa
            and group != "personamem/component"
            and prefix
            and len(ids) == units
            and not derived
            and source
            and meta.get("limit_sessions") is None
            and system.get("recall_mode") == "recall"
            and not meta.get("overrides", {}).get("constrain_ids")
            and units
            and run["status"] in {"complete", "replayed"}
        ),
        source=source,
        commit=system.get("octop_memory_commit"),
    )
    # Only compare persisted settings. Never return provider URLs or credentials.
    checks = {
        "数据集或评测方式": group,
        "主指标": metric,
        "数据指纹": (source, meta.get("history_sha256")),
        "单元 ID 或顺序": ids,
        "样本范围": (
            units,
            run["sessions"],
            run.get("queries"),
            cfg.get("user_indices"),
            cfg.get("limit_sessions"),
        ),
        "提炼模型或参数": (
            run.get("extractor"),
            cfg.get("extractor_provider", cfg.get("provider")),
            cfg.get("decoder"),
            cfg.get("endpoint_id"),
            _model(cfg.get("models", {}).get("extractor")),
        ),
        "回答模型": (
            run.get("reader"),
            cfg.get("reader_provider"),
            cfg.get("model_digests"),
            _model(summary.get("reader_spec")),
            summary.get("protocol"),
        ),
        "裁判或评分规则": (
            run.get("judge"),
            cfg.get("judge_provider", summary.get("judge_provider")),
            summary.get("endpoint_id"),
            _model(summary.get("judge_spec")),
            cfg.get("rubric_revision"),
            summary.get("unit"),
        ),
        "Top K": k,
        "召回方式": (
            system.get("recall_mode"),
            system.get("search_corpus"),
            cfg.get("backend"),
        ),
        "提炼策略": "native" if native else cfg.get("extraction_budget"),
        "评测参数": meta.get("overrides", {}),
    }
    if metric == "mcq_accuracy":
        # The auxiliary judge has no role in the primary prediction or score.
        checks.pop("裁判或评分规则")
    record["protocol"] = _fingerprint(checks)
    record["stamp"] = _fingerprint([meta, summary])
    return record, checks, native


def _pins(app):
    file = app.folder / "baselines.json"
    return artifacts.read(file) if file.is_file() else {}


def catalog(app):
    pins = _pins(app)
    rows = []
    for run in artifacts.runs(app.root, jobs=app.jobs()):
        if run["system"] != "octop":
            continue
        try:
            item, _, _ = _record(app.root, run)
            pin = pins.get(item["group"], {})
            item["pinned"] = (
                pin.get("id") == item["id"]
                and pin.get("stamp") == item["stamp"]
                and item["eligible"]
            )
            rows.append(item)
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            continue
    return dict(
        records=rows,
        stale=sorted(set(pins) - {r["group"] for r in rows if r["pinned"]}),
    )


def pin(app, data):
    # Indexing a large replay must not block the job tracker or cancellation.
    if data["id"] is not None:
        record, *_ = _details(app, data["id"])
        if record.get("integrity_error"):
            raise ValueError(record["integrity_error"])
        if not record["eligible"] or record["stamp"] != data["stamp"]:
            raise ValueError("只能固定未变更、有版本和有效成绩的完整原始运行")
    with app.lock:
        pins = _pins(app)
        group = data["group"]
        if data["id"] is None:
            pins.pop(group, None)
        else:
            run = artifacts.describe(app.root, data["id"])
            if run["system"] != "octop":
                raise ValueError("基准需要使用 Octop Memory")
            item, _, _ = _record(app.root, run)
            if (
                item["group"] != group
                or not item["eligible"]
                or item["stamp"] != data["stamp"]
            ):
                raise ValueError("只能固定未变更、有版本和有效成绩的完整原始运行")
            pins[group] = dict(id=item["id"], stamp=item["stamp"])
        if app.folder.is_symlink() or app.folder.parent.is_symlink():
            raise ValueError("不写入符号链接目录")
        app.folder.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", dir=app.folder, delete=False, encoding="utf-8"
        ) as f:
            json.dump(pins, f, ensure_ascii=False)
        Path(f.name).replace(app.folder / "baselines.json")
        return {"ok": True}


def _integrity_error(record, sessions, questions):
    if (
        not record["qa"]
        and list(dict.fromkeys(s["user"] for s in sessions)) != record["unit_ids"]
    ):
        return "实际回放单元 ID 与运行清单不一致"
    if len(sessions) != record["sessions"]:
        return "会话明细与汇总场次不一致"
    if record["metric"] == "success":
        if not 0 <= record["hits"] <= record["total"] <= len(sessions):
            return "提炼次数与实际会话不一致"
        return None
    if len(questions) != record["queries"] or len(
        {q["alignment"] for q in questions}
    ) != len(questions):
        return "缺少逐题记录或题目重复，无法一一对应"
    success, valid = OUTCOMES[record["metric"]]
    if (
        sum(q["status"] == success for q in questions) != record["hits"]
        or sum(q["status"] in valid for q in questions) != record["total"]
    ):
        return "逐题记录与汇总分数不一致"
    return None


def _details(app, run_id):
    data = artifacts.inspect_run(app.root, run_id, job=app.status(run_id))
    if data["run"]["system"] != "octop":
        raise ValueError("仅比较 Octop Memory 运行")
    record, checks, native = _record(app.root, data["run"])
    sessions = data["sessions"]
    if record["eligible"]:
        error = _integrity_error(record, sessions, data["questions"])
        if error:
            record.update(eligible=False, integrity_error=error)
    values = record["stats"]
    if sessions:
        if values["candidates"] is None:
            values["candidates"] = sum(s["candidates"] for s in sessions)
        for key in ("promoted", "conflicts"):
            if values[key] is None and all(
                s[key] is not None or not s["candidates"] for s in sessions
            ):
                values[key] = sum(s[key] or 0 for s in sessions)
        values["promotion"] = _rate(values["promoted"], values["candidates"])
        values["conflict"] = _rate(values["conflicts"], values["candidates"])
        values["episodes"] = sum(s["episodes"] for s in sessions)
        if values["atoms"] is None and all(s["active"] is not None for s in sessions):
            values["atoms"] = sum({s["user"]: s["active"] for s in sessions}.values())
    checks["实际会话和输入"] = [
        (s["user"], s["id"], s["input_sha256"]) for s in sessions
    ]
    return record, checks, native, data["questions"]


def compare(app, target, base=None):
    right, right_checks, policy, after = _details(app, target)
    result = dict(
        target=right, base=None, reasons=[], changes=[], counts={}, policy_changed=False
    )
    if not base:
        return result
    if base == target:
        raise ValueError("请选择两次不同的运行")
    left, left_checks, old_policy, before = _details(app, base)
    if left["group"] != right["group"]:
        raise ValueError("请选择同一数据集和评测方式")
    reasons = result["reasons"]
    result.update(base=left, policy_changed=policy != old_policy)
    reasons.extend(
        dict.fromkeys(
            r["integrity_error"] for r in (left, right) if r.get("integrity_error")
        )
    )
    if not reasons and (not left["eligible"] or not right["eligible"]):
        reasons.append("存在未完成、衍生、缺少版本或无有效成绩的运行")
    reasons.extend(k + "不同" for k, v in left_checks.items() if v != right_checks[k])
    if reasons:
        return result
    if left["metric"] == "success":
        return result
    by_id = {q["alignment"]: q for q in before}
    keys = {q["alignment"] for q in after}
    if set(by_id) != keys:
        reasons.append("题目、参考答案或会话数量无法一一对应")
        return result
    success, valid = OUTCOMES[left["metric"]]
    counts = Counter()
    changes = []
    for new in after:
        old = by_id[new["alignment"]]
        a, b = old["status"], new["status"]
        if a not in valid or b not in valid:
            counts["excluded"] += 1
            if (a in valid) != (b in valid):
                reasons.append("有效判分题目集合不同")
                return result
            continue
        kind = (
            ("gain" if b == success else "loss")
            if (a == success) != (b == success)
            else "same"
        )
        counts[kind] += 1
        if a != b:
            changes.append(
                dict(
                    kind=kind,
                    question=new["question"],
                    before=dict(n=old["n"], j=old["j"], status=a),
                    after=dict(n=new["n"], j=new["j"], status=b),
                )
            )
    result.update(counts=dict(counts), changes=changes)
    return result
