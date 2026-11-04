"""User-data lock is always acquired before an individual index lock."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from filelock import FileLock
from .user_state import data_lock

@lru_cache(maxsize=64)
def _index_lock(index_path):
    path=Path(index_path).resolve();path.parent.mkdir(parents=True,exist_ok=True)
    return FileLock(str(path)+'.lock',timeout=30)

@contextmanager
def knowledge_lock(index_path):
    with data_lock(),_index_lock(str(Path(index_path).resolve())):
        yield
