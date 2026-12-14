"""Lifecycle support for the released package and development checkouts."""


def close_memory(memory):
    close = getattr(memory, "close", None)
    if close is None:
        close = memory.backend.close
    close()
