"""Audit complete selected splits without expanding repeated LongMemEval-V2 histories."""

from collections import Counter

from memory_evals.core.files import dump

from .catalog import PROFILES
from .common import lines, read
from .prepare import validate


def check_v2(root):
    d = root / "data/longmemeval-v2"
    stacks = read(d / "haystacks/lme_v2_small.json")
    trajectories = set()
    for row in lines(d / "trajectories.jsonl"):
        if not row["goal"] or row["id"] in trajectories:
            raise ValueError("Invalid trajectory ID or missing goal")
        for s in row["states"]:
            if not {"action", "accessibility_tree"} <= s.keys():
                raise ValueError("Missing state fields")
        trajectories.add(row["id"])
    counts = Counter(trajectories=len(trajectories))
    for q in lines(d / "questions.jsonl"):
        refs = stacks.pop(q["id"])
        if not refs or len(set(refs)) != len(refs) or set(refs) - trajectories:
            raise ValueError("Invalid trajectory references")
        if not q["question"] or q["answer"] is None:
            raise ValueError("Invalid test input")
        counts["image_excluded" if q["image"] else "units"] += 1
    if stacks:
        raise ValueError("Unexpected V2 haystacks")
    return counts


def check(root, out):
    out.mkdir(parents=True, exist_ok=False)
    report = {}
    for key, profile in PROFILES.items():
        try:
            if key == "longmemeval-v2":
                counts = check_v2(root)
            else:
                counts = Counter()
                seen = set()
                for row in profile.load(root, None):
                    uid = row.get("user", row.get("task_id"))
                    if uid in seen:
                        raise ValueError("Duplicate unit ID")
                    seen.add(uid)
                    counts.update(validate(row, profile.mode))
                    counts["units"] += 1
                    for s in row.get("sessions", []):
                        counts["outside_window"] += s["excluded"].get(
                            "outside_window", 0
                        )
            if not counts["units"]:
                raise ValueError("No units")
            report[key] = dict(
                subset=profile.subset, mode=profile.mode, counts=dict(counts)
            )
        except Exception as exc:
            report[key] = {"error": f"{type(exc).__name__}: {exc}"}
        print(key, report[key], flush=True)
    dump(out / "check.json", report)
    if any("error" in x for x in report.values()):
        raise ValueError("Some profiles failed verification")
