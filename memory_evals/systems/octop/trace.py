"""Observe the public batch write without replacing promotion or parsing."""

from octop_memory.core import Memory

from memory_evals.systems.octop.ingest import UserMemory, _record


class CapturePending(Memory):
    def add_candidates(self, candidates):
        snapshots = [_record(c) for c in candidates]
        super().add_candidates(candidates)
        self.pending.extend(snapshots)


class ReplayMemory(UserMemory):
    memory_class = CapturePending

    def ingest(self, session_id, dialogue):
        self.memory.pending = []
        trace = super().ingest(session_id, dialogue)
        saved = {c["id"] for c in trace["candidates"]}
        trace["candidates_pending"] = [
            c for c in self.memory.pending if c["id"] in saved
        ]
        return trace
