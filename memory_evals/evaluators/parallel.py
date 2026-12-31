"""Score independent histories in bounded processes, publishing in replay order."""

import json
import multiprocessing
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import islice

from memory_evals.core import progress

from .judge import SUPPORT_SCHEMA
from .personamem import PersonaMemReader
from .scoring import assess


def _ranges(stream, saved):
    """Pass file ranges instead of copying large session traces through the pool."""
    previous = None
    offset = start = count = 0
    subset = None if saved is None else {}
    for line in stream:
        row = json.loads(line)
        if count and row["user"] != previous:
            yield start, offset, count, subset
            start += count
            offset = stream.tell() - len(line)
            count = 0
            subset = None if saved is None else {}
        previous = row["user"]
        count += 1
        if saved is not None:
            for q in row["questions"]:
                key = (previous, row["trace"]["session_id"], q["id"])
                subset[key] = saved.pop(key)
    if count:
        yield start, offset, count, subset


def _init_reader(legacy):
    # The parent has already validated legacy labels against the source.
    global _legacy
    _legacy = legacy


def _score_unit(path, unit, bounds, mode, support_spec, reader_spec):
    start, offset, count, saved = bounds
    progress.begin_worker(unit)
    if support_spec or reader_spec:
        from memory_evals.providers.factory import build_client

    support = (
        build_client(support_spec, schema=SUPPORT_SCHEMA) if support_spec else None
    )
    client = build_client(reader_spec) if reader_spec else None
    reader = PersonaMemReader(client) if client else None
    if reader:
        reader.legacy = _legacy
    with open(path, "rb") as stream:
        stream.seek(offset)
        records = list(
            assess(
                map(json.loads, islice(stream, count)),
                None,
                support,
                mode,
                reader=reader,
                saved=saved,
                start=start + 1,
            )
        )
    if saved or len(records) != count:
        raise ValueError("Incomplete replay")
    usage = [c.accumulator.snapshot() if c else None for c in (support, client)]
    return records, usage


def assess_parallel(stream, workers, mode, support, reader, saved):
    clients = (support, reader.client if reader else None)
    specs = []
    for client in clients:
        if client is not None and not getattr(client, "spec", None):
            raise ValueError(
                "Parallel scoring requires model specs for client isolation"
            )
        specs.append(client.spec if client else None)
    groups = enumerate(_ranges(stream, saved), 1)
    pending = deque()
    busy = set()
    exhausted = False
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_reader,
        initargs=(reader.legacy if reader else None,),
    ) as pool:
        try:
            while True:
                while (
                    not exhausted and len(busy) < workers and len(pending) < workers * 2
                ):
                    group = next(groups, None)
                    if group is None:
                        exhausted = True
                        break
                    unit, bounds = group
                    future = pool.submit(
                        _score_unit, stream.name, unit, bounds, mode, *specs
                    )
                    pending.append(future)
                    busy.add(future)
                if not pending:
                    break
                if not pending[0].done():
                    done, busy = wait(busy, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()  # Stop submitting on any worker failure.
                while pending and pending[0].done():
                    future = pending.popleft()
                    busy.discard(future)
                    records, usage = future.result()
                    for client, snapshot in zip(clients, usage, strict=True):
                        if snapshot is not None:
                            client.accumulator.merge(snapshot)
                    yield from records
        finally:
            for future in pending:
                future.cancel()
