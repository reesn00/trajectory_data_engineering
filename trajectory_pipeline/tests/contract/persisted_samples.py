"""P2 archives from both standalone and per-batch delivery directories."""
from pathlib import Path

from trajectory_pipeline.assembler.builder import samples_dir


def persisted_samples() -> list[Path]:
    default = samples_dir()
    return sorted([*default.glob("*.json"), *default.parent.glob(f"*/{default.name}/*.json")])
