"""Serialize persisted user data and roll back an interrupted restore on next access."""
from contextlib import contextmanager
from functools import lru_cache,wraps
import json
import os
from pathlib import Path
import shutil
import threading
from filelock import FileLock

LOCAL=threading.local()

def state_path():
    return Path(os.environ.get('USER_DATA_LOCK','outputs/.user_data.lock')).resolve()

@lru_cache(maxsize=32)
def _lock(path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    return FileLock(path,timeout=30)

def remove(path):
    path=Path(path)
    if path.is_symlink() or path.is_file():path.unlink(missing_ok=True)
    elif path.exists():shutil.rmtree(path)

def journal_path():return state_path().with_suffix('.restore.json')

def _write_journal(data):
    path=journal_path();temp=path.with_suffix('.tmp')
    with temp.open('w',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)

def recover_restore():
    path=journal_path()
    if not path.exists():return
    journal=json.loads(path.read_text(encoding='utf-8'))
    for item in reversed(journal['entries']):
        target,old,staged=map(Path,(item['target'],item['old'],item['staged']))
        if not journal.get('committed'):
            if old.exists():
                remove(target);os.replace(old,target)
            elif not item['existed']:remove(target)
        else:remove(old)
        remove(staged)
    path.unlink()

@contextmanager
def data_lock():
    with _lock(str(state_path())):
        depth=getattr(LOCAL,'depth',0)
        if depth==0:recover_restore()
        LOCAL.depth=depth+1
        try:yield
        finally:LOCAL.depth=depth

def guarded(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        with data_lock():return function(*args,**kwargs)
    return wrapped

def publish_restore(entries):
    """Caller holds data_lock; staged paths are siblings of their target."""
    journal={'committed':False,'entries':entries}
    _write_journal(journal)
    try:
        for item in entries:
            target,old,staged=map(Path,(item['target'],item['old'],item['staged']))
            if target.exists():os.replace(target,old)
            if staged.exists():os.replace(staged,target)
        journal['committed']=True;_write_journal(journal)
    except BaseException:
        recover_restore();raise
    recover_restore()
