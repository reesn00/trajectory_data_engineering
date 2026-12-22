import os
from dataclasses import dataclass
from pathlib import Path

from trajectory_pipeline import storage

PACKAGE = Path(__file__).resolve().parents[1]
OUTPUT = PACKAGE / "output" / storage.DEFAULT_SAMPLES_PARENT


def confined(root: Path, path: Path) -> Path:
    candidate = (root / path).resolve()
    if (not candidate.is_relative_to(root) or ".." in path.parts
            or candidate != (root / path).absolute()):
        raise ValueError("路径超出批次目录")
    return candidate


@dataclass(frozen=True)
class RunLayout:
    root: Path

    @classmethod
    def create(cls, batch_id: str, configured: str | None):
        base = OUTPUT.resolve()
        path = PACKAGE / configured.replace("${run.batch_id}", batch_id) if configured else base / batch_id
        reserved = os.path.isreserved(path) if hasattr(os.path, "isreserved") else path.is_reserved()
        if "${" in str(path) or reserved:
            raise ValueError("无法解析批次目录")
        root = confined(base, path)
        if root.parent != base or path.absolute() != root:
            raise ValueError("运行根必须是 output/pipeline 下的独立批次目录")
        return cls(root)

    @property
    def ledger(self):
        return confined(self.root, Path("orchestration/run.json"))

    def location(self, kind: str) -> Path:
        if kind in {"p1_set", "p2_set", "p3_set", "t_set"}:
            return self.root
        return self.members(kind)

    def members(self, kind: str) -> Path:
        from trajectory_pipeline.assembler.builder import samples_dir

        paths = {
            "event_audit": self.root / "orchestration/event_audit.json",
            "trajectory_audit": self.root / "orchestration/trajectory_audit.json",
            "native_report": self.root / "orchestration/native_audit.json",
            "native_gold": self.root / "inbox/gold.json",
            "native_set": self.root / "native",
            "plan": self.root / "plan.json", "p1_set": self.root,
            "review_record": self.root / "orchestration/review.json",
            "p1_report": self.root / "orchestration/p1_report.json",
            "refined_dir": storage.refined_dir(self.root),
            "p2_set": samples_dir(self.root), "p3_set": storage.views_dir(self.root),
            "t_set": storage.task_views_dir(self.root), "scout_dir": self.root / "scout",
            "scores": self.root / "orchestration/scores.json",
            "scout_stats": self.root / "scout/trajectory_stats.json",
            "candidates": self.root / "scout/trajectory_candidates.jsonl",
        }
        return confined(self.root, paths[kind])


def source_folder(plan, name):
    base = plan.layout.root.parent
    root = confined(base, Path(name))
    if root == plan.layout.root or not root.is_dir() or root.parent != base:
        raise ValueError("来源必须是独立的批次目录")
    return root
