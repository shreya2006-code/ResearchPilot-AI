"""Document-scoped, reference-counted in-process concurrency locks."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class _LockEntry:
    """Internal lock + active/waiting reference count for one document ID."""

    lock: threading.Lock
    refcount: int = 0


class DocumentLockManager:
    """Reference-counted per-document lock manager for single-process serialization.

    Serializes concurrent indexing/reindexing operations targeting the *same*
    ``document_id`` within one Python process without blocking unrelated
    documents. Waiting callers are counted before acquiring the per-document
    lock, and entries are removed only when ``refcount`` reaches zero so entries
    are never evicted while held or awaited and memory never leaks.

    Note: this manager is strictly in-process. Cross-process / multi-worker
    safety is enforced by PostgreSQL row-level ``SELECT ... FOR UPDATE`` locks
    on ``documents(id)`` during database write phases.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._entries: dict[uuid.UUID, _LockEntry] = {}

    @property
    def active_lock_count(self) -> int:
        """Return the number of currently tracked document lock entries."""
        with self._guard:
            return len(self._entries)

    @contextmanager
    def acquire(self, document_id: uuid.UUID) -> Iterator[None]:
        """Acquire the exclusive in-process lock for ``document_id``."""
        with self._guard:
            entry = self._entries.get(document_id)
            if entry is None:
                entry = _LockEntry(lock=threading.Lock(), refcount=0)
                self._entries[document_id] = entry
            entry.refcount += 1

        acquired = False
        try:
            entry.lock.acquire()
            acquired = True
            yield
        finally:
            if acquired:
                entry.lock.release()
            with self._guard:
                entry.refcount -= 1
                if entry.refcount == 0 and self._entries.get(document_id) is entry:
                    del self._entries[document_id]
