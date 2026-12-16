"""Recoverable file-set publication under the source batch lock."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

from trajectory_pipeline.common.atomic import replace_snapshot
from trajectory_pipeline.executor.archive import scan_credentials

from .layout import confined
from .ledger import digest, save


class Conflict(ValueError):
    """The target is neither the recorded old nor new version."""


def safe_path(root, name):
    relative = Path(name)
    if (relative.is_absolute() or relative.drive or not relative.parts
            or any(":" in part or part.endswith((" ", ".")) for part in relative.parts)):
        raise ValueError("Invalid transaction member")
    path = confined(root, relative)
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("Invalid file")
    return path


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def snapshot(root, names):
    return {key: fingerprint(safe_path(root, key)) for key in sorted(set(names))}


def checked(path):
    data = path.read_bytes()
    text = data.decode("utf-8-sig")
    if scan_credentials(text):
        raise ValueError("Unsafe file")
    return data


def publish(path, data):
    if data is None:
        path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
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


def journal(path, state, phase):
    state = dict(state, phase=phase)
    save(path, {"record": state, "checksum": digest(state)})
    return state


def load(path):
    doc = json.loads(path.read_text("utf-8"))
    if doc["checksum"] != digest(doc["record"]):
        raise Conflict("Changed transaction")
    return doc["record"]


def reconcile(source, job, state, *, reverse=False):
    """Preflight the entire set before the first replace, including unchanged dependencies."""
    target = "before" if reverse else "after"
    changes = []
    for name in sorted(state["before"].keys() | state["after"].keys()):
        old = state["before"].get(name)
        new = state["after"].get(name)
        dest = safe_path(source, name)
        current = fingerprint(dest)
        expected = state[target].get(name)
        if current not in (old, new):
            raise Conflict("Concurrent change")
        if state["phase"] == "committed" and current != new:
            raise Conflict("Committed file changed")
        if state["phase"] == "rolled_back" and current != old:
            raise Conflict("Restored file changed")
        if current == expected:
            continue
        origin = safe_path(job, target + "/" + name)
        if fingerprint(origin) != expected:
            raise Conflict("Changed snapshot")
        changes.append((dest, current, origin, expected))
    for dest, current, origin, expected in changes:
        data = checked(origin) if expected else None
        if (data is not None and hashlib.sha256(data).hexdigest() != expected) or fingerprint(dest) != current:
            raise Conflict("Changed during commit")
        publish(dest, data)


def settle(source, job, state, *, rollback=False):
    path = job / "orchestration" / "transaction.json"
    if state["phase"] == "rolled_back":
        reconcile(source, job, state, reverse=True)
        return state
    if rollback or state["phase"] == "rolling_back":
        if state["phase"] == "committed":
            reconcile(source, job, state)
        state = journal(path, state, "rolling_back")
        reconcile(source, job, state, reverse=True)
        return journal(path, state, "rolled_back")
    if state["phase"] not in ("prepared", "committed"):
        raise Conflict("Unknown transaction state")
    if state["phase"] == "committed":
        reconcile(source, job, state)
        return state
    try:
        reconcile(source, job, state)
    except Conflict:
        raise
    except Exception:
        state = journal(path, state, "rolling_back")
        reconcile(source, job, state, reverse=True)
        return journal(path, state, "rolled_back")
    return journal(path, state, "committed")
