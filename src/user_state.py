"""Serialize persisted user-data mutations and recover interrupted restores."""
from __future__ import annotations

import json
import os
import shutil
import threading
from collections.abc import Callable
from contextlib import contextmanager
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any, TypeVar

from filelock import FileLock

F = TypeVar("F", bound=Callable[..., Any])

LOCAL = threading.local()
_RW_COND = threading.Condition()
_ACTIVE_READERS = 0
_ACTIVE_WRITER = False
_WAITING_WRITERS = 0


def state_path() -> Path:
    return Path(os.environ.get("USER_DATA_LOCK", "outputs/.user_data.lock")).resolve()


@lru_cache(maxsize=32)
def _lock(path: str) -> FileLock:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return FileLock(path, timeout=30)


def remove(path: str | Path) -> None:
    target = Path(path)
    if target.is_symlink() or target.is_file():
        target.unlink(missing_ok=True)
    elif target.exists():
        shutil.rmtree(target)


def journal_path() -> Path:
    return state_path().with_suffix(".restore.json")


def _write_journal(data: dict[str, Any]) -> None:
    path = journal_path()
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def recover_restore() -> None:
    path = journal_path()
    if not path.exists():
        return
    journal = json.loads(path.read_text(encoding="utf-8"))
    for item in reversed(journal["entries"]):
        target, old, staged = map(Path, (item["target"], item["old"], item["staged"]))
        if not journal.get("committed"):
            if old.exists():
                remove(target)
                os.replace(old, target)
            elif not item["existed"]:
                remove(target)
        else:
            remove(old)
        remove(staged)
    path.unlink()


@contextmanager
def read_lock():
    """Allow concurrent in-process reads while respecting exclusive write/restore barriers."""
    global _ACTIVE_READERS
    depth = getattr(LOCAL, "depth", 0)
    read_depth = getattr(LOCAL, "read_depth", 0)
    if depth > 0 or read_depth > 0:
        LOCAL.read_depth = read_depth + 1
        try:
            yield
        finally:
            LOCAL.read_depth = read_depth
        return

    if journal_path().exists():
        with data_lock():
            pass

    with _RW_COND:
        while _ACTIVE_WRITER or _WAITING_WRITERS > 0:
            _RW_COND.wait()
        _ACTIVE_READERS += 1
    LOCAL.read_depth = 1
    try:
        yield
    finally:
        LOCAL.read_depth = 0
        with _RW_COND:
            _ACTIVE_READERS -= 1
            if _ACTIVE_READERS == 0:
                _RW_COND.notify_all()


@contextmanager
def data_lock():
    """Exclusive cross-process and in-process write barrier with crash-safe restore recovery."""
    global _ACTIVE_WRITER, _WAITING_WRITERS
    depth = getattr(LOCAL, "depth", 0)
    if depth > 0:
        LOCAL.depth = depth + 1
        try:
            yield
        finally:
            LOCAL.depth = depth
        return
    if getattr(LOCAL, "read_depth", 0) > 0:
        raise RuntimeError("Cannot upgrade read_lock to exclusive data_lock on the same thread")

    with _RW_COND:
        _WAITING_WRITERS += 1
        try:
            while _ACTIVE_WRITER or _ACTIVE_READERS > 0:
                _RW_COND.wait()
            _ACTIVE_WRITER = True
        finally:
            _WAITING_WRITERS -= 1

    try:
        with _lock(str(state_path())):
            recover_restore()
            LOCAL.depth = 1
            try:
                yield
            finally:
                LOCAL.depth = 0
    finally:
        with _RW_COND:
            _ACTIVE_WRITER = False
            _RW_COND.notify_all()


def guarded(function: F) -> F:
    @wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        with data_lock():
            return function(*args, **kwargs)

    return wrapped  # type: ignore[return-value]


def read_guarded(function: F) -> F:
    @wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        with read_lock():
            return function(*args, **kwargs)

    return wrapped  # type: ignore[return-value]


def publish_restore(entries: list[dict[str, Any]]) -> None:
    """Caller holds data_lock; staged paths are siblings of their target."""
    journal = {"committed": False, "entries": entries}
    _write_journal(journal)
    try:
        for item in entries:
            target, old, staged = map(Path, (item["target"], item["old"], item["staged"]))
            if target.exists():
                os.replace(target, old)
            if staged.exists():
                os.replace(staged, target)
        journal["committed"] = True
        _write_journal(journal)
    except BaseException:
        recover_restore()
        raise
    recover_restore()
