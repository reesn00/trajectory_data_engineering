from __future__ import annotations

import ast
from pathlib import Path

import pytest

from trajectory_pipeline.executor import orchestrator
from trajectory_pipeline.executor.branches import RunLedger
from trajectory_pipeline.executor.mode import (
    AGENT,
    DEFAULT_EXECUTOR_MODE,
    ENV_EXECUTOR_MODE,
    EXECUTOR_MODES,
    SCRIPTED,
    configured_mode,
)
from trajectory_pipeline.executor.orchestrator import (
    Orchestrator,
    RunConfig,
    RunRecord,
)
from trajectory_pipeline.executor.steps import aggregator as aggregator_step
from trajectory_pipeline.executor.steps import article as article_step
from trajectory_pipeline.executor.steps.search import Candidate

_REPO = Path(__file__).resolve().parents[3]


class _Recorder:
    """替掉两条链的入口，记下「谁被调用了、拿到什么参数」。"""

    def __init__(self, result=None) -> None:
        self.calls: list[dict] = []
        self._result = result

    async def __call__(self, driver, perceptor, ledger, candidate, *args, **kw):
        self.calls.append({"candidate": candidate, "args": args, "kw": dict(kw)})
        return self._result


class _ArityRecorder:
    def __init__(self, name: str, result=None) -> None:
        self.name = name
        self.calls: list[dict] = []
        self._result = result

    async def __call__(self, *args, **kw):
        self.calls.append({"name": self.name, "args": args, "kw": dict(kw)})
        return self._result

    @property
    def called(self) -> bool:
        return bool(self.calls)


class Test环境变量:
    def test_未设则默认scripted(self):
        assert configured_mode(env={}) == SCRIPTED
        assert DEFAULT_EXECUTOR_MODE == SCRIPTED

    @pytest.mark.parametrize("value", ["  agent ", "AGENT", "agent"])
    def test_agent生效且大小写与空白不敏感(self, value):
        assert configured_mode(env={ENV_EXECUTOR_MODE: value}) == AGENT

    def test_显式scripted与未设同值(self):
        """显式写 scripted 与没设是同一个结果——它不是「灰度失败」。"""
        assert configured_mode(env={ENV_EXECUTOR_MODE: "scripted"}) == SCRIPTED

    def test_空串按未设处理(self):
        """与「设了但打错」是两回事：前者是常态，后者是事故。"""
        assert configured_mode(env={ENV_EXECUTOR_MODE: "   "}) == SCRIPTED

    def test_未知值报错不猜(self):
        with pytest.raises(ValueError) as ei:
            configured_mode(env={ENV_EXECUTOR_MODE: "agentt"})
        assert "agentt" in str(ei.value)
        assert "scripted" in str(ei.value)      # 说清它会静默跑成什么

    def test_两值与模块常量同源(self):
        assert set(EXECUTOR_MODES) == {SCRIPTED, AGENT}


class Test构造期准入:
    def test_默认构造是scripted(self):
        """既有调用点零改动——加配置的第一纪律。"""
        orch = Orchestrator(None, None)
        assert orch._mode == SCRIPTED
        assert orch._hermes_target is None

    def test_agent_requires_hermes(self):
        with pytest.raises(ValueError, match="Hermes"):
            Orchestrator(None, None, RunConfig(executor_mode=AGENT))

    def test_aggregator_requires_hermes_pilot(self):
        cfg = RunConfig(executor_mode=AGENT, discovery_path="aggregator")
        with pytest.raises(ValueError, match="aggregator"):
            Orchestrator(None, None, cfg, hermes_target=object())

    def test_scripted_rejects_hermes(self):
        with pytest.raises(ValueError, match="executor_mode=agent"):
            Orchestrator(None, None, hermes_target=object())

    def test_模式落进RunRecord(self):
        """批次级属性：**每一份存档都要能自己回答「这批是谁跑的」**。"""
        orch = Orchestrator(None, None, RunConfig(executor_mode=AGENT),
                            hermes_target=object())
        assert orch._mode == AGENT
        rec = RunRecord(task_id="T1", title="t", query="q", search_url="u",
                        executor_mode=orch._mode)
        assert rec.to_json()["executor_mode"] == AGENT


class TestRunConfig字段:
    """``executor_mode`` 的产地唯一性（A3-1 转正，方案 13 §6.1）。

    值活在 :class:`RunConfig`——Orchestrator 不再收 ``executor_mode``
    关键字。两个产地等于两种真相：构造器能绕开 config 传模式的那一天，
    「这批是谁跑的」就有了两个互相矛盾的答案来源。
    """

    def test_默认scripted零改动(self):
        """既有调用点零改动——加配置的第一纪律。"""
        assert RunConfig().executor_mode == SCRIPTED

    def test_未知取值报错不猜(self):
        """取值合法性在 RunConfig.__post_init__ 查（构造 Orchestrator
        之前就炸），文案沿用 mode.py 的纪律原文。"""
        with pytest.raises(ValueError) as ei:
            RunConfig(executor_mode="自动")
        text = str(ei.value)
        assert "自动" in text                 # 说清收到什么
        assert "scripted" in text             # 说清它会静默跑成什么

    def test_Orchestrator从config读模式(self):
        orch = Orchestrator(None, None, RunConfig(executor_mode=AGENT),
                            hermes_target=object())
        assert orch._mode == AGENT

    def test_Orchestrator不再收executor_mode关键字(self):
        """kwarg 已删——还传就是 TypeError，钉死「产地只有 config」。"""
        with pytest.raises(TypeError):
            Orchestrator(None, None, executor_mode=AGENT)


class Test依赖方向:
    FILES = (
        "executor/hermes_pilot.py",
        "executor/steps/visit.py",
        "executor/orchestrator.py",
        "executor/mode.py",
    )

    @staticmethod
    def _runtime_imports(text: str) -> list[str]:
        """取**运行时**会执行的 import，跳过 ``if TYPE_CHECKING:`` 里的。"""
        tree = ast.parse(text)
        skipped: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and _is_type_checking(node.test):
                for sub in ast.walk(node):
                    skipped.add(id(sub))
        out: list[str] = []
        for node in ast.walk(tree):
            if id(node) in skipped:
                continue
            if isinstance(node, ast.Import):
                out.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                out.append(node.module or "")
        return out

    @pytest.mark.parametrize("rel", FILES)
    def test_运行时不import_llm(self, rel):
        path = _REPO / "trajectory_pipeline" / rel
        bad = [
            name for name in self._runtime_imports(
                path.read_text(encoding="utf-8")
            )
            if name.startswith("trajectory_pipeline.llm")
        ]
        assert not bad, f"{rel} 在运行时 import 了 {bad}"


def _is_type_checking(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "TYPE_CHECKING"


class Test分派:
    async def test_agent_uses_hermes_player(self, monkeypatch):
        from unittest.mock import AsyncMock

        player = AsyncMock(return_value="hermes-result")
        monkeypatch.setattr(orchestrator, "visit_player", player)
        target = object()
        orch = Orchestrator(None, None, RunConfig(executor_mode=AGENT), hermes_target=target)
        rec = RunRecord("T1", "功夫", "q", "u", executor_mode=AGENT)
        got = await orch._visit_guarded(
            Candidate("https://x.test/", "站点", 1), RunLedger("T1"), rec, title="功夫",
        )
        assert got == "hermes-result"
        assert player.await_args.args[0] is target

    async def test_scripted模式走visit_site(self, monkeypatch):
        scripted = _Recorder(result="scripted-result")
        monkeypatch.setattr(orchestrator.visit_step, "visit_site", scripted)
        orch = Orchestrator(None, None)
        rec = RunRecord(task_id="T1", title="功夫", query="q", search_url="u")
        from trajectory_pipeline.executor.branches import RunLedger

        got = await orch._visit_guarded(
            Candidate(url="https://x.test/", text="站点", rank=1),
            RunLedger(task_id="T1"), rec, title="功夫",
        )
        assert got == "scripted-result"
        assert len(scripted.calls) == 1

    def _patch_intermediates(self, monkeypatch):
        rec = {
            "agg/scripted": _ArityRecorder("agg/scripted",
                                           result="ir-agg-scripted"),
            "article/scripted": _ArityRecorder("article/scripted",
                                               result="ir-article-scripted"),
        }
        monkeypatch.setattr(
            aggregator_step, "visit_aggregator", rec["agg/scripted"])
        monkeypatch.setattr(
            article_step, "visit_article", rec["article/scripted"])
        return rec

    async def test_scripted模式走scripted_两路径各自对位(self, monkeypatch):
        rec = self._patch_intermediates(monkeypatch)
        for path, key in (("aggregator", "agg/scripted"),
                          ("article", "article/scripted")):
            orch = Orchestrator(None, None, RunConfig(discovery_path=path))
            await orch._intermediate_guarded(
                Candidate(url="https://x.test/", text="t", rank=1),
                RunLedger(task_id="T1"),
                RunRecord(task_id="T1", title="功夫", query="q", search_url="u"),
            )
            assert rec[key].called
            # scripted 链**带 perceptor**（三道判断题都跑），
            # 且不带 title / gatekeeper_events——那些是 agent 链的东西
            assert len(rec[key].calls[0]["args"]) == 4
            assert "title" not in rec[key].calls[0]["kw"]
            assert "gatekeeper_events" not in rec[key].calls[0]["kw"]

    @pytest.mark.parametrize("scope", ["aggregate", "unknown_title"])
    async def test_scoped_tasks_rejected_before_scripted_dispatch(self, scope):
        orch = Orchestrator(None, None, RunConfig(executor_mode="scripted"))
        with pytest.raises(ValueError, match="agent"):
            await orch.run("T1", "", search_query="q", user_prompt="u",
                           provenance={"task_scope": scope})


class TestLLM调用账本:
    def test_只补缺戳不重盖(self):
        """多个候选 sequential 共用同一个账本 list：先访问的候选已盖过，
        重盖会把旧条目刷成新时间——账本的 ts 是该候选的成本封口时间。"""
        from trajectory_pipeline.executor.orchestrator import _stamp_llm_calls

        calls = [{"ts": "2026-10-17T00:00:00+00:00", "model": "old"},
                 {"model": "new"}]
        _stamp_llm_calls(calls)
        assert calls[0]["ts"] == "2026-10-17T00:00:00+00:00"  # 原样
        assert calls[1]["ts"]                     # 补上了
        assert calls[1]["ts"] != calls[0]["ts"]   # 新戳不是复制旧戳
        ts_after_first_pass = calls[1]["ts"]
        _stamp_llm_calls(calls)                    # 幂等：再盖一遍不变
        assert calls[1]["ts"] == ts_after_first_pass

    def test_空账本是空操作(self):
        from trajectory_pipeline.executor.orchestrator import _stamp_llm_calls

        calls: list[dict] = []
        _stamp_llm_calls(calls)                    # 不炸、不加
        assert calls == []

    async def test_scripted批账本恒空但键照落(self, monkeypatch):
        """scripted 不碰账本，但 ``to_json`` 里**键要照落**——
        「没问模型」与「没这个键」在下游是两回事（gatekeeper_events
        同款纪律）。"""
        scripted = _Recorder(result="scripted-result")
        monkeypatch.setattr(orchestrator.visit_step, "visit_site", scripted)
        orch = Orchestrator(None, None)
        rec = RunRecord(task_id="T1", title="功夫", query="q", search_url="u")
        await orch._visit_guarded(
            Candidate(url="https://x.test/", text="站点", rank=1),
            RunLedger(task_id="T1"), rec, title="功夫",
        )
        assert rec.llm_calls == []
        assert rec.to_json()["llm_calls"] == []
