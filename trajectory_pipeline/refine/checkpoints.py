"""Commit each completed sidecar with its digest and cumulative call budget."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from trajectory_pipeline.common.atomic import write_json_atomic
from trajectory_pipeline.common.refine_sidecar import SIDECAR_SCHEMA_VERSION

from .batch import RefineReport
from .prompt import REFINE_PROMPT_VERSION


class RefinementJournal:
    def __init__(self, root: Path, fingerprint: str, semantic: bool, limit: int):
        self.path = root / "orchestration" / "refinement.json"
        self.identity = dict(p1=fingerprint, semantic=semantic, limit=limit,
                             schema=SIDECAR_SCHEMA_VERSION, prompt=REFINE_PROMPT_VERSION)
        self.metrics = dict(calls=0, attempted=0, failed=0, written=0, fallbacks=0)
        self.files: dict[str, str] = {}
        self.pending = ""
        self.progress = {}
        if self.path.is_symlink():
            raise ValueError("Invalid journal path")
        if self.path.exists():
            data = json.loads(self.path.read_text("utf-8"))
            if data["identity"] != self.identity:
                raise ValueError("Refinement settings changed")
            self.pending = data["pending"]
            self.progress = data.get("progress", {})
            self.files = data["files"]
            self.metrics = data["metrics"]

    def committed(self, path: Path) -> bool:
        if path.name not in self.files:
            return False
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.files[path.name]:
            raise ValueError("Committed sidecar changed")
        return True

    def _save(self):
        write_json_atomic(self.path, dict(identity=self.identity, pending=self.pending,
                                          files=self.files, metrics=self.metrics, progress=self.progress))

    def begin(self, path: Path, estimated_calls: int, workers: int):
        self.pending = path.name
        self.progress = dict(planned_chunks=estimated_calls, completed_chunks=0,
                             completed_groups=0, workers=workers)
        self._save()

    def advance(self, chunks: int):
        # Counts only. This is not a receipt for an unfinished sidecar.
        self.progress["completed_groups"] += 1
        self.progress["completed_chunks"] += chunks
        self._save()

    def commit(self, path: Path, report: RefineReport):
        if self.pending != path.name or report.written != 1:
            raise ValueError("Unexpected refinement commit")
        self.files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.metrics["written"] += 1
        self.metrics["calls"] += report.calls_used
        self.metrics["attempted"] += report.attempted
        self.metrics["failed"] += report.failed_attempted
        self.metrics["fallbacks"] += report.chunk_fallbacks
        self.pending = ""
        self._save()
