"""Cross-system and strict comparison tests with synthetic chronological data."""

import hashlib
import json
import sys

import pytest

from pure_memory.__main__ import main


@pytest.fixture
def cases(tmp_path):
    prepared = tmp_path / "data" / "longmemeval-s"
    prepared.mkdir(parents=True)

    def session(i, question):
        return {
            "id": f"s{i}",
            "dialogue": [
                {
                    "id": f"t{i}",
                    "timestamp": "2026-01-01T00:00:00Z",
                    "role": "user",
                    "content": f"private-history-{i}",
                }
            ],
            "questions": [question],
        }

    unit = {
        "user": "unit",
        "sessions": [
            session(
                1, {"id": "q", "question": "private-history-1", "evidence": ["s1"]}
            ),
            session(
                2, {"id": "n", "abstain": True, "question": "missing", "evidence": []}
            ),
        ],
    }
    data = json.dumps(unit).encode()
    (prepared / "cases.jsonl").write_bytes(data)
    source = tmp_path / "external"
    source.mkdir()
    manifest = {
        "dataset": "longmemeval-s",
        "sha256": hashlib.sha256(data).hexdigest(),
        "mode": "raw-turns-v1",
        "k": 5,
    }
    payload = {
        "system": "test <demo>",
        "spec": manifest,
        "rows": {"unit/q": ["t1"], "unit/n": []},
    }
    (source / "longmemeval-s.json").write_text(json.dumps(payload))
    return tmp_path


def run(monkeypatch, root, out, *options):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pure_memory",
            "benchmark",
            "--datasets",
            "longmemeval-s",
            "--prepared",
            str(root / "data"),
            "--out",
            str(root / out),
            *map(str, options),
        ],
    )
    main()


def test_paired_report_and_strict_replay(monkeypatch, cases):
    run(monkeypatch, cases, "first")
    run(
        monkeypatch, cases, "same", "--baseline", cases / "first", "--require-identical"
    )
    record = json.loads((cases / "same/index.json").read_text())["longmemeval-s"]
    assert record["changed_responses"] == []
    run(
        monkeypatch,
        cases,
        "second",
        "--baseline",
        cases / "first",
        "--predictions",
        cases / "external",
    )
    report = json.loads((cases / "second/index.json").read_text())["longmemeval-s"]
    assert report["summary"]["all@5"] == 1 and report["summary"]["p95_ms"] is None
    assert (
        report["summary"]["nonempty_negative"] == 0
        and report["summary"]["negative"] == 1
    )
    assert report["baseline"] == record["baseline"]
    html = (cases / "second/index.html").read_text()
    assert "test &lt;demo&gt;" in html and "test <demo>" not in html
    assert all(
        "private-history-" not in p.read_text() for p in (cases / "second").iterdir()
    )
    with pytest.raises(FileExistsError):
        run(monkeypatch, cases, "first")
    path = cases / "first/longmemeval-s.json"
    old = json.loads(path.read_text())
    old["rows"]["unit/n"]["response_sha256"] = "0" * 64
    path.write_text(json.dumps(old))
    with pytest.raises(SystemExit, match="1 search responses changed"):
        run(
            monkeypatch,
            cases,
            "diff",
            "--baseline",
            cases / "first",
            "--require-identical",
        )
    assert json.loads((cases / "diff/index.json").read_text())["longmemeval-s"][
        "changed_responses"
    ] == ["unit/n"]


@pytest.mark.parametrize(
    "change",
    [
        "future",
        "missing",
        "extra",
        "wrong-input",
        "repeat",
        "over-budget",
        "wrong-k",
        "duplicate-key",
    ],
)
def test_reject_invalid_predictions(monkeypatch, cases, change):
    path = cases / "external/longmemeval-s.json"
    obj = json.loads(path.read_text())
    if change == "future":
        obj["rows"]["unit/q"] = ["t2"]
    if change == "missing":
        del obj["rows"]["unit/n"]
    if change == "extra":
        obj["rows"]["unit/z"] = []
    if change == "wrong-input":
        obj["spec"]["sha256"] = "0" * 64
    if change == "repeat":
        obj["rows"]["unit/q"] = ["t1", "t1"]
    if change == "over-budget":
        obj["rows"]["unit/q"] = ["t1"] * 6
    if change == "wrong-k":
        obj["spec"]["k"] = 9
    text = json.dumps(obj)
    if change == "duplicate-key":
        text = text.replace('"unit/n": []', '"unit/n": [], "unit/n": []')
    path.write_text(text)
    with pytest.raises(ValueError):
        run(monkeypatch, cases, "rejected", "--predictions", cases / "external")
    assert not (cases / "rejected/index.json").exists()
