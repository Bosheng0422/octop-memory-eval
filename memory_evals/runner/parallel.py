"""Bounded process workers. Only the parent publishes the ordered replay."""

import json
import multiprocessing
import sys
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory

from memory_evals.core import progress
from memory_evals.core.files import dump
from memory_evals.core.system import ExtractionUnavailable
from memory_evals.metrics.extraction import summarize
from memory_evals.providers.metering import MeteredLLMClient


def _init_worker(first_failed):
    global _first_failed
    _first_failed = first_failed


def _mark_failure(unit):
    with _first_failed.get_lock():
        _first_failed.value = min(unit, _first_failed.value)


def _accumulator(system):
    client = getattr(system, "client", None)
    return client.accumulator if isinstance(client, MeteredLLMClient) else None


def _worker(factory, uid, sessions, unit, out, shard, info, k, start, queries):
    from memory_evals.runner.replay import _write_unit

    progress.begin_worker(unit)
    counts = Counter()
    error = None
    with factory() as system, shard.open("w", encoding="utf-8") as stream:
        try:
            _write_unit(
                uid,
                sessions,
                unit,
                system,
                out,
                stream,
                info,
                counts,
                count=start,
                turns=0,
                queries=queries,
                k=k,
                failure_path=shard.with_suffix(".error"),
                first_failed=_first_failed,
            )
        except ExtractionUnavailable as exc:
            # Custom exceptions need not survive pickle. Raise again in the parent.
            _mark_failure(unit)
            error = exc.extraction
        except Exception:
            _mark_failure(unit)
            raise
        meter = _accumulator(system)
        return counts, meter.snapshot() if meter else None, error


def _drain(shard, stream, position, committed):
    """Expose only complete lines of the earliest unfinished unit for resume."""
    if not shard.exists():
        return position, committed
    with shard.open("rb") as source:
        source.seek(position)
        for line in source:
            if not line.endswith(b"\n"):
                break
            stream.write(line.decode("utf-8"))
            position += len(line)
            committed += 1
        stream.flush()
    return position, committed


def run_parallel(groups, workers, factory, system, out, stream, info, k, counts):
    ids = []
    pending = deque()
    count = turns = queries = committed = position = 0
    meter = _accumulator(system)
    context = multiprocessing.get_context("spawn")
    first_failed = context.Value("q", sys.maxsize)
    groups = iter(groups)
    exhausted = False
    # Keep feeding idle processes even if the earliest unit takes longer. Bound
    # out-of-order results on disk and never queue the whole dataset in memory.
    with (
        TemporaryDirectory(dir=out, prefix=".units-") as tmp,
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_init_worker,
            initargs=(first_failed,),
        ) as pool,
    ):
        try:
            while True:
                busy = {f for f, _, _ in pending if not f.done()}
                while (
                    not exhausted
                    and len(busy) < workers
                    and len(pending) < 2 * workers
                    and first_failed.value == sys.maxsize
                ):
                    group = next(groups, None)
                    if group is None:
                        exhausted = True
                        break
                    uid, history = group
                    sessions = list(history)
                    ids.append(uid)
                    unit = len(ids)
                    shard = Path(tmp) / f"{unit}.jsonl"
                    future = pool.submit(
                        _worker,
                        factory,
                        uid,
                        sessions,
                        unit,
                        out,
                        shard,
                        info,
                        k,
                        count,
                        queries,
                    )
                    count += len(sessions)
                    queries += sum(len(s["questions"]) for s in sessions)
                    turns += sum(len(s["dialogue"]) for s in sessions)
                    pending.append((future, shard, count))
                    busy.add(future)
                if not pending:
                    break
                future, shard, end = pending[0]
                if not future.done():
                    wait(busy, timeout=0.25, return_when=FIRST_COMPLETED)
                # Check completion before reading to avoid racing the final flush.
                complete = future.done()
                previous = committed
                position, committed = _drain(shard, stream, position, committed)
                if committed != previous:
                    progress.emit("committed", sessions=committed)
                if not complete:
                    continue
                quality, usage, error = future.result()
                counts.update(quality)
                if usage is not None:
                    meter.merge(usage)
                if error is not None:
                    report = json.loads(shard.with_suffix(".error").read_bytes())
                    report.update(
                        extraction=summarize(counts),
                        extractor_usage=system.usage_summary(),
                    )
                    dump(out / "extraction.json", report)
                    raise ExtractionUnavailable(error)
                if committed != end:
                    raise ValueError("Incomplete replay from unit worker")
                shard.unlink()
                position = 0
                pending.popleft()
        finally:
            first_failed.value = 0
            for future, _, _ in pending:
                future.cancel()
    return count, turns, queries, ids
