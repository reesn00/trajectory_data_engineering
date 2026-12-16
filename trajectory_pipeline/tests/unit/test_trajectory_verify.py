"""轨道 B（现场核验）的编排与双轨报表测试。

不需要真浏览器：编排层只看得到 ``PageDriverLike`` 与 ``_attempt`` 的返回值，
测试替身注入在这两处。真驱动只在生产入口 ``default_driver`` 里出现。
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest

from trajectory_pipeline.evaluation.trajectory_eval import bridge
from trajectory_pipeline.evaluation.trajectory_eval import parse as parsemod
from trajectory_pipeline.evaluation.trajectory_eval import record as recordmod
from trajectory_pipeline.evaluation.trajectory_eval import report as rpt
from trajectory_pipeline.evaluation.trajectory_eval import states
from trajectory_pipeline.evaluation.trajectory_eval import verify as verifymod
from trajectory_pipeline.executor.branches import SiteOutcome
from trajectory_pipeline.perception.base import Observation

# ── 语料 ──────────────────────────────────────────────────────────

_OBS = Observation(
    url="https://v.a.com/play/1",
    page_title="琅琊榜 第1集",
    body_text="琅琊榜 在线观看",
    video_tag_count=1,
    iframe_count=0,
)


def _record(**overrides):
    base = {
        "schema_version": 1,
        "trajectory_id": "T001__run1",
        "task_id": "T001",
        "title": "琅琊榜",
        "created_at": "2026-12-01T10:00:00+08:00",
        "driver": "camofox",
        "messages": [
            {"role": "system", "content": "你是助手"},
            {"role": "user", "content": "找琅琊榜"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "goto",
                             "arguments": '{"url":"https://v.a.com/v/1"}'},
            }]},
            {"role": "tool", "tool_call_id": "c1", "content": ""},
            {"role": "assistant", "content": "找到了 https://v.a.com/play/1"},
        ],
        "tools": [{"type": "function", "function": {"name": "goto"}}],
        "meta": {},
    }
    base.update(overrides)
    return recordmod.parse_record(base)


def _unit(unit_id="u1", url="https://v.a.com/v/1") -> parsemod.SiteUnit:
    return parsemod.SiteUnit(
        unit_id=unit_id, site_index=1, site_url=url,
        landed_url=url, step_start=0, step_end=1,
    )


def _attempt(branch=None, *, reached=True, evidence="现场证据"):
    return verifymod._Attempt(
        outcome=SiteOutcome(
            url="https://v.a.com/play/1",
            branch=branch,
            evidence=evidence,
            question="playback.success" if branch is None else "business.signal",
            reached=reached,
            site_url="https://v.a.com/v/1",
            play_page_url="https://v.a.com/play/1" if reached else "",
        ),
        site_obs=_OBS,
        player_obs=_OBS if reached else None,
        notes=("已开独立 tab",),
    )


def _config(**overrides) -> verifymod.VerificationConfig:
    base = dict(driver="camofox", max_sites=5, budget_sec=60.0,
                per_site_timeout_sec=30.0, max_chars=2000)
    base.update(overrides)
    return verifymod.VerificationConfig(**base)


# ══════════════════════════════════════════════════════════════════
# 红线与可比性
# ══════════════════════════════════════════════════════════════════


class Test红线与可比性:
    def test_凭据形态命中(self):
        assert verifymod.credential_reason(
            "https://user:pw@a.com/v/1")
        assert verifymod.credential_reason(
            "https://a.com/v/1?access_token=abc")
        assert verifymod.credential_reason(
            "https://a.com/v/1?JSESSIONID=abc")

    def test_干净URL不误报(self):
        assert verifymod.credential_reason("https://a.com/v/1?p=2") == ""

    def test_理由串不含URL(self):
        """红线：理由会进报表，把 URL 抄进去等于把凭据写进产物。"""
        url = "https://a.com/v/1?cookie=secret-value"
        reason = verifymod.credential_reason(url)
        assert url not in reason
        assert "secret-value" not in reason

    def test_可比性看驱动是否一致(self):
        record = _record(driver="camofox")
        assert verifymod.is_comparable(record, "camofox")
        assert not verifymod.is_comparable(record, "obscura")
        assert not verifymod.is_comparable(record, "")


# ══════════════════════════════════════════════════════════════════
# 编排：预算 / 缓存 / 失败隔离
# ══════════════════════════════════════════════════════════════════


class Test编排:
    def test_凭据URL不访问也不落URL(self, monkeypatch):
        called = []

        async def _never(*args, **kwargs):
            called.append(True)
            raise AssertionError("凭据 URL 不许访问")

        monkeypatch.setattr(verifymod, "_attempt", _never)
        verifier = verifymod.SiteVerifier(
            driver=object(), perceptor=object(), config=_config())
        result = asyncio.run(
            verifier.verify(
                [_unit(url="https://v.a.com/v/1?cookie=abc")],
                record=_record(),
            )
        )["u1"]
        assert not called
        assert result.status == verifymod.VERIFY_UNAVAILABLE
        assert result.requested_url == ""
        assert result.outcome is None

    def test_驱动不一致只报不可比(self, monkeypatch):
        async def _ok(*args, **kwargs):
            return _attempt()

        monkeypatch.setattr(verifymod, "_attempt", _ok)
        verifier = verifymod.SiteVerifier(
            driver=object(), perceptor=object(),
            config=_config(driver="obscura"))
        result = asyncio.run(
            verifier.verify([_unit()], record=_record(driver="camofox"))
        )["u1"]
        assert result.status == verifymod.VERIFY_NOT_COMPARABLE
        assert result.comparable is False
        # 现场结论**保留**：drift 要报得出来
        assert result.verified_branch is None
        assert "不一致" in result.reason

    def test_成功结果跨站点缓存(self, monkeypatch):
        calls = []

        async def _ok(*args, **kwargs):
            calls.append(kwargs.get("url"))
            return _attempt()

        monkeypatch.setattr(verifymod, "_attempt", _ok)
        verifier = verifymod.SiteVerifier(
            driver=object(), perceptor=object(), config=_config())
        results = asyncio.run(
            verifier.verify(
                [
                    _unit("u1", "https://v.a.com/v/1?a=1"),
                    _unit("u2", "https://v.a.com/v/1?b=2"),
                ],
                record=_record(),
            )
        )
        assert len(calls) == 1
        assert results["u2"].cached is True
        assert results["u2"].status == verifymod.VERIFY_OK

    def test_失败不缓存(self, monkeypatch):
        calls = []

        async def _boom(*args, **kwargs):
            calls.append(1)
            raise ValueError("boom")

        monkeypatch.setattr(verifymod, "_attempt", _boom)
        verifier = verifymod.SiteVerifier(
            driver=object(), perceptor=object(), config=_config())
        results = asyncio.run(
            verifier.verify(
                [
                    _unit("u1", "https://v.a.com/v/1"),
                    _unit("u2", "https://v.a.com/v/1"),
                ],
                record=_record(),
            )
        )
        assert len(calls) == 2
        assert results["u1"].status == verifymod.VERIFY_UNAVAILABLE
        assert "ValueError" in results["u1"].reason

    def test_预算耗尽不调用驱动(self, monkeypatch):
        async def _never(*args, **kwargs):
            raise AssertionError("预算耗尽后不许再访问")

        monkeypatch.setattr(verifymod, "_attempt", _never)
        verifier = verifymod.SiteVerifier(
            driver=object(), perceptor=object(), config=_config(budget_sec=0))
        result = asyncio.run(
            verifier.verify([_unit()], record=_record()))["u1"]
        assert result.status == verifymod.VERIFY_UNAVAILABLE
        assert "预算" in result.reason

    def test_超出单轨迹站点上限(self, monkeypatch):
        async def _ok(*args, **kwargs):
            return _attempt()

        monkeypatch.setattr(verifymod, "_attempt", _ok)
        verifier = verifymod.SiteVerifier(
            driver=object(), perceptor=object(), config=_config(max_sites=1))
        results = asyncio.run(
            verifier.verify(
                [_unit("u1"), _unit("u2", "https://v.b.com/v/2")],
                record=_record(),
            )
        )
        assert results["u1"].ok
        assert results["u2"].status == verifymod.VERIFY_UNAVAILABLE
        assert "max_sites" in results["u2"].reason

    def test_单站超时只影响本站(self, monkeypatch):
        async def _slow(*args, **kwargs):
            await asyncio.sleep(0.05)
            return _attempt()

        monkeypatch.setattr(verifymod, "_attempt", _slow)
        verifier = verifymod.SiteVerifier(
            driver=object(), perceptor=object(),
            config=_config(per_site_timeout_sec=0.001, budget_sec=10))
        result = asyncio.run(
            verifier.verify([_unit()], record=_record()))["u1"]
        assert result.status == verifymod.VERIFY_UNAVAILABLE
        assert "超时" in result.reason

    def test_轨迹播放页命中凭据时不请求且理由不带URL(self, monkeypatch):
        async def _ok(*args, **kwargs):
            return _attempt()

        monkeypatch.setattr(verifymod, "_attempt", _ok)
        unit = _unit()
        secret_url = "https://v.a.com/play/1?cookie=abc"
        unit = parsemod.SiteUnit(
            unit_id=unit.unit_id, site_index=1, site_url=unit.site_url,
            landed_url=unit.landed_url, play_page_url=secret_url,
            step_start=0, step_end=1,
        )
        verifier = verifymod.SiteVerifier(
            driver=object(), perceptor=object(), config=_config())
        result = asyncio.run(
            verifier.verify([unit], record=_record()))["u1"]
        assert result.ok
        joined = "；".join(result.notes)
        assert "凭据" in joined
        assert secret_url not in joined
        assert "abc" not in joined

    def test_没有分支结论记不可用(self, monkeypatch):
        async def _empty(*args, **kwargs):
            return verifymod._Attempt(
                outcome=None, site_obs=None, player_obs=None, notes=())

        monkeypatch.setattr(verifymod, "_attempt", _empty)
        verifier = verifymod.SiteVerifier(
            driver=object(), perceptor=object(), config=_config())
        result = asyncio.run(
            verifier.verify([_unit()], record=_record()))["u1"]
        assert result.status == verifymod.VERIFY_UNAVAILABLE
        assert "分支结论" in result.reason


# ══════════════════════════════════════════════════════════════════
# 双轨报表
# ══════════════════════════════════════════════════════════════════

_GOLD = {
    "schema_version": 1,
    "gold_version": "2026-12-01",
    "split": "calibration",
    "gold_basis": "historical",
    "gold_freshness_hours": None,
    "rows": [{
        "gold_id": "G1",
        "task_id": "T001",
        "url": "https://v.a.com/v/1",
        "site_url": "https://v.a.com",
        "branch": None,
        "category": "playable",
        "pool": "positive",
        "source_kind": "human",
        "captured_at": "2026-12-13T10:00:00+08:00",
    }],
}


def _verification(unit_id="T001__run1__site-1", **overrides):
    base = {
        "unit_id": unit_id,
        "status": verifymod.VERIFY_OK,
        "driver": "camofox",
        "comparable": True,
        "requested_url": "https://v.a.com/play/1",
        "outcome": _attempt().outcome,
        "site_obs": _OBS,
        "player_obs": _OBS,
    }
    base.update(overrides)
    return verifymod.SiteVerification(**base)


class Test双轨报表:
    def _report(self, verification, gold=None):
        return bridge.evaluate_trajectories(
            [_record()],
            gold=gold if gold is not None else _GOLD,
            verifications={"T001__run1": {
                "T001__run1__site-1": verification}},
        )

    def test_核验成功时B轨出分且与A并列(self):
        report = self._report(_verification())
        site = report.trajectories[0].sites[0]
        assert site.track_a["D-4"].state in states.SCORE_STATES
        assert site.track_b.verification_status == "ok"
        assert site.track_b.verified_branch is None
        assert site.track_b.items["D-4"].state in states.SCORE_STATES
        assert site.track_b.items["D-5"].state in states.SCORE_STATES
        assert site.track_b.items["D-6"].state in states.SCORE_STATES
        # 两轨各自保留自己的分，不合并
        payload = site.to_json()
        assert payload["track_a"]["D-4"]["score"] is not None
        assert payload["track_b"]["items"]["D-4"]["score"] is not None

    def test_轨迹unresolved对现场成功记为不可比(self):
        """``unresolved`` 是「没结论」，不是「与成功矛盾」。"""
        report = self._report(_verification())
        site = report.trajectories[0].sites[0]
        assert site.trajectory_branch == parsemod.BRANCH_UNRESOLVED
        assert site.track_b.drift == rpt.DRIFT_NOT_COMPARABLE

    def test_historical金标下B的D10不比较(self):
        report = self._report(_verification())
        item = report.trajectories[0].sites[0].track_b.items["D-10"]
        assert item.state == "untestable"
        assert any("gold_basis" in r for r in item.reasons)

    def test_current金标且新鲜时D10可比较(self):
        gold = dict(_GOLD)
        gold["gold_basis"] = "current"
        gold["gold_freshness_hours"] = 24 * 365
        report = self._report(_verification(), gold=gold)
        item = report.trajectories[0].sites[0].track_b.items["D-10"]
        assert item.state != "untestable", item.reasons

    def test_不可比时B整块测不成但不影响A(self):
        report = self._report(_verification(
            status=verifymod.VERIFY_NOT_COMPARABLE, comparable=False,
            reason="驱动不一致"))
        site = report.trajectories[0].sites[0]
        assert site.track_b.verification_status == "not_comparable"
        assert site.track_b.drift == rpt.DRIFT_NOT_COMPARABLE
        assert all(
            i.state == "untestable" for i in site.track_b.items.values())
        assert site.track_a["D-4"].state in states.SCORE_STATES

    def test_未核验时B全部测不成(self):
        report = bridge.evaluate_trajectories([_record()], gold=_GOLD)
        site = report.trajectories[0].sites[0]
        assert site.track_b.verification_status == "unavailable"
        assert site.track_b.verified_branch is None
        assert all(
            i.state == "untestable" for i in site.track_b.items.values())

    def test_现场分支没有判断点时D5测不成(self):
        """§4.3：``question`` 补不出 ⇒ D-5 无可判对象。"""
        report = self._report(_verification(outcome=SiteOutcome(
            url="https://v.a.com/play/1",
            branch="mystery_branch",
            evidence="现场证据",
            question="",
            reached=True,
            site_url="https://v.a.com/v/1",
            play_page_url="https://v.a.com/play/1",
        )))
        item = report.trajectories[0].sites[0].track_b.items["D-5"]
        assert item.state == "untestable"
        assert any("questions" in r for r in item.reasons)

    def test_漂移分类(self):
        assert bridge._drift_of("blocked", "blocked") == rpt.DRIFT_SAME
        assert bridge._drift_of(None, None) == rpt.DRIFT_SAME
        # 「一边说看不了、一边说成功」是矛盾，不是过期
        assert bridge._drift_of("blocked", None) == rpt.DRIFT_CONFLICT
        assert bridge._drift_of(None, "broken") == rpt.DRIFT_CONFLICT
        # 没结论就没得比
        assert bridge._drift_of("unresolved", None) == rpt.DRIFT_NOT_COMPARABLE
        assert bridge._drift_of("blocked", "login_required") == rpt.DRIFT_DRIFT


class Test异步入口:
    def test_驱动起不来只降级B轨(self):
        @asynccontextmanager
        async def _broken(kind):
            raise verifymod.VerificationUnavailable("服务没起")
            yield  # pragma: no cover

        report = asyncio.run(bridge.evaluate_trajectories_verified(
            [_record()],
            gold=_GOLD,
            driver_factory=_broken,
            perceptor_factory=lambda title: object(),
        ))
        row = report.trajectories[0]
        assert row.status in (states.STATUS_PARTIAL, states.STATUS_SCORED)
        assert row.sites[0].track_b.verification_status == "unavailable"
        # A 轨照旧出分
        assert row.sites[0].track_a["D-4"].state in states.SCORE_STATES

    def test_整条链路跑通_核验结果进报表(self, monkeypatch):
        async def _ok(*args, **kwargs):
            return _attempt()

        monkeypatch.setattr(verifymod, "_attempt", _ok)

        @asynccontextmanager
        async def _driver(kind):
            yield object()

        report = asyncio.run(bridge.evaluate_trajectories_verified(
            [_record(
                messages=[
                    {"role": "system", "content": "你是助手"},
                    {"role": "user", "content": "找琅琊榜"},
                    {"role": "assistant", "content": "",
                     "tool_calls": [{
                         "id": "c1", "type": "function",
                         "function": {"name": "goto",
                                      "arguments": '{"url":"https://v.a.com/v/1"}'},
                     }]},
                    {"role": "tool", "tool_call_id": "c1", "content": ""},
                    {"role": "assistant", "content": "找到了"},
                ],
                tools=[{"type": "function", "function": {"name": "goto"}}],
            )],
            gold=_GOLD,
            driver_factory=_driver,
            perceptor_factory=lambda title: object(),
        ))
        site = report.trajectories[0].sites[0]
        assert site.track_b.verification_status == "ok"
        assert site.track_b.items["D-4"].state in states.SCORE_STATES
