"""User-data lock is acquired before an individual index lock."""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from filelock import FileLock

from .user_state import data_lock, read_lock


@lru_cache(maxsize=64)
def _index_lock(index_path: str) -> FileLock:
    path = Path(index_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path) + ".lock", timeout=30)


@contextmanager
def knowledge_lock(index_path: str | Path):
    """Exclusive write lock for index builds and knowledge-base mutations."""
    with data_lock(), _index_lock(str(Path(index_path).resolve())):
        yield


@contextmanager
def knowledge_read_lock(index_path: str | Path):
    """Shared in-process read lock + per-index lock for reading knowledge/index safely."""
    with read_lock(), _index_lock(str(Path(index_path).resolve())):
        yield
