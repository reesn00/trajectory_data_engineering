"""Single writer per batch. Replace only complete, flushed JSON snapshots."""
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from trajectory_pipeline.common.atomic import replace_snapshot


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


@contextmanager
def exclusive(path: Path, resume: bool):
    root = path.parent.parent
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
        path.parent.mkdir()
    elif not path.is_file():
        raise ValueError("缺少可恢复台账")
    with batch_lock(path.with_suffix(".lock")):
        yield


@contextmanager
def batch_lock(lock: Path):
    if lock.is_symlink():
        raise ValueError("无效锁路径")
    with lock.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def save(path: Path, data: dict):
    from trajectory_pipeline.executor.archive import scan_credentials

    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    if scan_credentials(payload):
        raise ValueError("台账包含疑似凭据，拒绝写入")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(payload.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        replace_snapshot(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
