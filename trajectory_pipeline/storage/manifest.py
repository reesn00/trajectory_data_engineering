"""File identity and task checkpoint contracts. No directory-wide discovery or writes."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ArtifactManifest:
    batch_id: str
    kind: str
    schema_version: str
    files: tuple[tuple[str, str], ...]

    @classmethod
    def capture(cls, root: Path, paths: Iterable[Path], *, batch_id: str,
                kind: str, schema_version: str) -> ArtifactManifest:
        """Hash only declared files. Paths are absolute or relative to the batch root."""
        if not all(x.strip() for x in (batch_id, kind, schema_version)):
            raise ValueError("Missing artifact identity")
        root = root.resolve(strict=True)
        files = {}
        for path in paths:
            source = (root / path).resolve(strict=True)
            name = source.relative_to(root).as_posix()
            if name in files:
                raise ValueError(f"Repeated artifact: {name}")
            digest = hashlib.sha256()
            with source.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            files[name] = digest.hexdigest()
        return cls(batch_id, kind, schema_version, tuple(sorted(files.items())))

    @property
    def fingerprint(self) -> str:
        identity = (self.batch_id, self.kind, self.schema_version, self.files)
        return hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()


class TaskState(str, Enum):
    STARTED = "started"
    FAILED = "failed"
    ARCHIVED = "archived"
    UNTRUSTED = "untrusted"
    COMPLETE = "complete"


@dataclass(frozen=True)
class TaskCheckpoint:
    batch_id: str
    plan_fingerprint: str
    plan_index: int
    task_identity: str
    run_id: str
    state: TaskState
    archive: ArtifactManifest | None = None
    pool_receipt: str | None = None
    failure_code: str | None = None

    def __post_init__(self) -> None:
        if self.plan_index < 0 or not all(x.strip() for x in (
            self.batch_id, self.plan_fingerprint, self.task_identity, self.run_id
        )):
            raise ValueError("Invalid task identity")
        if not isinstance(self.state, TaskState):
            raise ValueError("Unknown task state")
        if self.archive is not None and (
            self.archive.batch_id != self.batch_id or self.archive.kind != "p1_set"
            or len(self.archive.files) != 1
        ):
            raise ValueError("Expected one P1 file for this batch")
        if self.state in (TaskState.ARCHIVED, TaskState.UNTRUSTED, TaskState.COMPLETE):
            if self.archive is None:
                raise ValueError("Missing P1 manifest")
        if self.state == TaskState.COMPLETE and not self.pool_receipt:
            raise ValueError("Missing pool decision receipt")
        if self.state == TaskState.FAILED and not self.failure_code:
            raise ValueError("Missing failure code")
