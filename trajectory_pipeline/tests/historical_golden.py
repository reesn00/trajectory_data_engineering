"""只读核验清理前的特定标注批次，不将历史数据混入当前黄金集。"""
from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess

import pytest


_ROOT = Path(__file__).resolve().parents[2]
_REV = "636ddb62fc886b75031f4dec6d97202800d3a8a5"


@lru_cache
def historical_text(name: str, *, dataset: str = "data") -> str:
    if dataset not in {"data", "data_scout"} or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Unknown historical fixture")
    git = shutil.which("git")
    if not git or subprocess.run(
        [git, "cat-file", "-e", _REV], cwd=_ROOT, stderr=subprocess.DEVNULL,
    ).returncode:
        pytest.skip("当前检出缺少清理前的历史黄金集快照 " + _REV)
    return subprocess.check_output(
        [git, "show", f"{_REV}:trajectory_pipeline/evaluation/golden/{dataset}/{name}"],
        cwd=_ROOT, encoding="utf-8",
    )


def historical_rows(name: str) -> list[dict]:
    return [json.loads(line) for line in historical_text(name).splitlines() if line.strip()]
