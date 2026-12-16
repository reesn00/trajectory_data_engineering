"""Runtime-neutral stage contracts."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Mapping

Status = Literal["passed", "failed", "error", "paused", "not_run", "skipped"]
Effect = Literal["READ_ONLY", "CREATE", "REBUILD", "MUTATE", "EXTERNAL_WRITE"]
Policy = Literal["REUSE", "RECOMPUTE", "CHECKPOINT", "RECONCILE", "MANUAL"]
EXIT = {"passed": 0, "failed": 1, "error": 2, "paused": 2, "not_run": 2, "skipped": 0}


@dataclass(frozen=True)
class Finding:
    code: str
    severity: Literal["INFO", "DEGRADED", "FATAL"]
    message: str = ""


@dataclass(frozen=True)
class ArtifactRef:
    name: str
    path: Path
    kind: str
    producer: str
    batch_id: str
    schema_version: str
    fingerprint: str
    files: tuple[str, ...]


@dataclass(frozen=True)
class StageResult:
    status: Status
    # Handlers declare members, the runner commits and fingerprints them.
    outputs: Mapping[str, tuple[Path, ...]] = field(default_factory=dict)
    findings: tuple[Finding, ...] = ()
    metrics: Mapping[str, int] = field(default_factory=dict)
    pending: Path | None = None
    summary: str = ""

    @property
    def exit_code(self) -> int:
        return EXIT[self.status]


@dataclass(frozen=True)
class StageContext:
    root: Path
    batch_id: str
    stage_id: str
    params: Mapping[str, Any]
    inputs: Mapping[str, ArtifactRef]
    recovering: bool
    checkpoint: Callable[[dict], None]
    previous: Mapping[str, Any]


Handler = Callable[[StageContext], StageResult | Awaitable[StageResult]]


@dataclass(frozen=True)
class StageSpec:
    plugin: str
    stage: str
    params_schema: type
    inputs: Mapping[str, str] = field(default_factory=dict)
    outputs: Mapping[str, str] = field(default_factory=dict)
    required_gates: tuple[str, ...] = ()
    effect: Effect = "READ_ONLY"
    resume_policy: Policy = "RECOMPUTE"
    handler: str | None = None
    version: str = "1"
    runner: str = "inprocess"
    required: bool = True
    allow_skip: bool = False
    allow_continue: bool = False
    validate_result: Callable[[StageResult], bool] | None = None
