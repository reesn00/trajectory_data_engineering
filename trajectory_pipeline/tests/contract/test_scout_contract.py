"""scout 契约测试:交接面是格式不是 import(沿用 tests/contract/test_p2_contract.py 的风格)。"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SCOUT_DIR = Path("trajectory_pipeline/evaluation/scout")


def _sources() -> list[Path]:
    return sorted(p for p in SCOUT_DIR.glob("*.py") if p.name != "__init__.py")


def _imports(path: Path) -> set[str]:
    """抓所有 import 的模块名(绝对 + 相对)。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.add(a.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                mod = f"{'.' * node.level}{mod}"
            out.add(mod)
    return out


# ── A1:scout 不 import executor 顶层 ────────────────────────────


class TestNoExecutorTopLevelImport:
    """scout 必须只走 P2 文件格式,不 import executor 运行时。

    理由:scout 是「评估侧的纯计算」,如果 import executor 顶层,
    executor 改 dataclass / 字段名都会让 scout 编译红,
    而 scout 自身用不到那些字段。
    """

    @pytest.mark.parametrize("path", _sources(), ids=lambda p: p.name)
    def test_不import_executor_top_level(self, path: Path) -> None:
        for mod in _imports(path):
            assert not mod.startswith("trajectory_pipeline.executor"), (
                f"{path.name} import 了 {mod};"
                "scout 不该绑死 executor 当前版本"
            )


# ── A2:fail_closed.py 字面量唯一性 ──────────────────────────────


class TestFailClosedLiteralSync:
    """scout/fail_closed.py 的 L5/AUTO 字面量必须从 executor 镜像,**不**许复制。"""

    FAIL_CLOSED_LITERALS = (
        "credential_leak", "driver_missing", "timeout", "driver_error",
        "vlm_error",
    )

    def test_只import不写字面量(self) -> None:
        p = SCOUT_DIR / "fail_closed.py"
        src = p.read_text(encoding="utf-8")
        # 该模块只允许 import L5_FAIL_CLOSED_NOTES / AUTO_REVIEW_NOTES
        # 不许手写这些字符串
        for tok in self.FAIL_CLOSED_LITERALS:
            assert tok not in src, (
                f"fail-closed 字面量 {tok!r} 出现于 {p.name};"
                "只能从 executor.arbitration.L5_FAIL_CLOSED_NOTES 或"
                "executor.review_queue.AUTO_REVIEW_NOTES 镜像"
            )

    def test_导入的是真源常量(self) -> None:
        # scout 子包不直接 import executor;真源镜像在
        # evaluation 包内的 _fail_closed_notes。锁这个链路的两端:
        # 1. 镜像模块从 executor 真源 import
        # 2. scout 子包从镜像模块 import
        mirror = Path("trajectory_pipeline/evaluation/_fail_closed_notes.py")
        mirror_imps = _imports(mirror)
        assert "trajectory_pipeline.executor.arbitration" in mirror_imps
        assert "trajectory_pipeline.executor.review_queue" in mirror_imps

        scout_fc = SCOUT_DIR / "fail_closed.py"
        scout_imps = _imports(scout_fc)
        assert "trajectory_pipeline.evaluation._fail_closed_notes" in scout_imps
        # 反向:scout 自己不能再 import executor,否则破坏「不绑死当前版本」约束
        assert not any(
            m.startswith("trajectory_pipeline.executor")
            for m in scout_imps
        )


class TestNonSampleBranchMirror:
    """positive 守卫用的非样本分支镜像链路（与 fail-closed 同款纪律）。

    真源在 ``executor.branches.NON_SAMPLE_BRANCHES``；scout 不 import
    executor，经 evaluation 包内 ``_non_sample_branches`` 镜像引用。
    """

    def test_镜像从真源import且scout从镜像import(self) -> None:
        mirror = Path("trajectory_pipeline/evaluation/_non_sample_branches.py")
        mirror_imps = _imports(mirror)
        assert "trajectory_pipeline.executor.branches" in mirror_imps
        # 镜像只能 import,不能手抄分支字面量（否则漂成两本规则书）
        src = mirror.read_text(encoding="utf-8")
        assert "unresolved" not in src and "player_unverified" not in src

        scout_policy = SCOUT_DIR / "policy.py"
        scout_imps = _imports(scout_policy)
        assert "trajectory_pipeline.evaluation._non_sample_branches" in scout_imps
        assert not any(
            m.startswith("trajectory_pipeline.executor")
            for m in scout_imps
        )
