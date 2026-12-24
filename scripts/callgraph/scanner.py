import ast
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .models import EXCLUDED, PACKAGE, ROOT


@dataclass
class Source:
    path: str
    package: str
    tree: ast.Module


@dataclass
class Snapshot:
    revision: str
    sources: dict[str, Source]
    configs: dict[str, str]


def _include(path):
    parts = PurePosixPath(path).parts
    return (not EXCLUDED.intersection(parts) and
            (path.endswith(".py") or (parts[:2] == ("orchestration", "configs")
                                     and path.endswith(".yaml"))))


def _git(root, *args, data=None):
    result = subprocess.run(["git", "-C", str(root), *args], input=data, capture_output=True)
    if result.returncode:
        raise ValueError(result.stderr.decode("utf8", errors="replace").strip())
    return result.stdout


def _blobs(root, revision):
    # Read blobs in one batch. A baseline must never run historical Python or check it out.
    entries = _git(root, "ls-tree", "-rz", revision, "--", PACKAGE)
    files = []
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        meta, path = entry.split(b"\t", 1)
        mode, kind, oid = meta.split()
        name = path.decode("utf8").removeprefix(PACKAGE + "/")
        if kind == b"blob" and mode != b"120000" and _include(name):
            files.append((name, oid))
    raw = _git(root, "cat-file", "--batch", data=b"".join(oid + b"\n" for _, oid in files))
    pos = 0
    for name, oid in files:
        end = raw.index(b"\n", pos)
        key, kind, size = raw[pos:end].split()
        if key != oid or kind != b"blob":
            raise ValueError(f"Unexpected git object for {name}")
        pos = end + 1
        yield name, raw[pos:pos + int(size)]
        pos += int(size) + 1


def _local(folder):
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder).as_posix()
        if _include(name) and path.is_file() and not path.is_symlink():
            yield name, path.read_bytes()


def scan(base: str | None = None, root: Path = ROOT) -> Snapshot:
    if base:
        rev = _git(root, "rev-parse", "--verify", "--end-of-options", base + "^{commit}").decode().strip()
        files = _blobs(root, rev)
    else:
        rev, files = "worktree", _local(root / PACKAGE)
    snapshot = Snapshot(rev, {}, {})
    for name, data in files:
        text = data.decode("utf-8-sig")
        if name.endswith(".yaml"):
            snapshot.configs[PurePosixPath(name).stem] = text
            continue
        path = PurePosixPath(name)
        mod = ".".join(path.with_suffix("").parts)
        package = ".".join((PACKAGE, *path.parent.parts))
        if path.name == "__init__.py":
            mod = mod.rpartition(".")[0]
        snapshot.sources[mod] = Source(name, package, ast.parse(text, filename=name))
    if "orchestration.cli" not in snapshot.sources:
        raise ValueError(f"No orchestration.cli in {rev}")
    return snapshot
