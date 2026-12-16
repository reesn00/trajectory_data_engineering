"""模型轨迹评估：反向解析器与六态报表的行为测试。

契约层面的不变式在 ``tests/contract/test_trajectory_eval_contract.py``；
这里钉的是「渲染 → 逆解析」往返、站点切分、两轨不合并与放行判定。
"""

from __future__ import annotations

import pytest

from trajectory_pipeline.assembler.views import render_observation
from trajectory_pipeline.evaluation.trajectory_eval import parse as parsemod
from trajectory_pipeline.evaluation.trajectory_eval import report as rpt
from trajectory_pipeline.evaluation.trajectory_eval import states

# ── 语料 ──────────────────────────────────────────────────────────

_OBS = {
    "page_title": "琅琊榜 - 示例站",
    "url": "https://v.a.com/play/1",
    "body_text": "琅琊榜 全集\n第 1 集",
    "interactive_elements": [
        {"role": "button", "name": "播放"},
        {"role": "link", "name": "下一集"},
    ],
    "links": [{"text": "首页", "href": "https://v.a.com/"}],
    "video_tag_count": 1,
    "iframe_count": 2,
    "degraded": [],
    "truncated": {"source": False, "view": False},
}


def _tool_msg(call_id: str, obs: dict | str) -> dict:
    content = obs if isinstance(obs, str) else render_observation(obs)
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _assistant_call(call_id: str, name: str, arguments: dict) -> dict:
    import json

    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(
                arguments, ensure_ascii=False)},
        }],
    }


def _messages(*steps, final: str = "找到了：https://v.a.com/play/1") -> list[dict]:
    out = [
        {"role": "system", "content": "你是助手"},
        {"role": "user", "content": "找琅琊榜"},
    ]
    out.extend(steps)
    out.append({"role": "assistant", "content": final})
    return out


# ══════════════════════════════════════════════════════════════════
# 逆向解析
# ══════════════════════════════════════════════════════════════════


class Test逆解析:
    def test_渲染后能解析回主要字段(self):
        parsed = parsemod.parse_observation_text(render_observation(_OBS))
        assert parsed["page_title"] == _OBS["page_title"]
        assert parsed["url"] == _OBS["url"]
        assert parsed["body_text"] == _OBS["body_text"]
        assert parsed["video_tag_count"] == 1
        assert parsed["iframe_count"] == 2
        assert parsed["interactive_elements"] == [
            {"role": "button", "name": "播放"},
            {"role": "link", "name": "下一集"},
        ]
        assert parsed["links"] == [
            {"text": "首页", "href": "https://v.a.com/"}]
        assert not parsed["reverse_parse_gaps"]

    def test_obscura方言按标签解析(self):
        obs = dict(_OBS)
        obs["interactive_elements"] = [{"tag": "button", "label": "播放"}]
        parsed = parsemod.parse_observation_text(render_observation(obs))
        assert parsed["interactive_elements"] == [
            {"tag": "button", "label": "播放"}]

    def test_降级与截断如实还原(self):
        obs = dict(_OBS)
        obs["degraded"] = ["links", "interactive"]
        obs["truncated"] = {"source": True, "view": True}
        obs["body_refined"] = True
        obs["body_refined_lines"] = 12
        parsed = parsemod.parse_observation_text(render_observation(obs))
        assert parsed["degraded"] == ["links", "interactive"]
        assert parsed["truncated"] == {"source": True, "view": True}
        assert parsed["body_refined"] is True
        assert parsed["body_refined_lines"] == 12

    def test_空观察返回空字典(self):
        assert parsemod.parse_observation_text("") == {}
        assert parsemod.parse_observation_text(
            parsemod.MISSING_OBSERVATION_TEXT) == {}

    def test_读原语只还原被读的那一块(self):
        obs = {
            "url": "https://v.a.com/",
            "page_title": "首页",
            "read": "interactive",
            "interactive_elements": [{"role": "link", "name": "琅琊榜"}],
        }
        parsed = parsemod.parse_observation_text(render_observation(obs))
        assert parsed["read"] == "interactive"
        assert parsed["interactive_elements"] == [
            {"role": "link", "name": "琅琊榜"}]
        # 没读正文——文本里没有这一段，记 gap，不补假值
        assert parsed["body_text"] == ""
        assert "body" in parsed["reverse_parse_gaps"]

    def test_动作错误还原(self):
        obs = dict(_OBS)
        obs["action_error"] = "元素不可见"
        parsed = parsemod.parse_observation_text(render_observation(obs))
        assert parsed["action_error"] == "元素不可见"


# ══════════════════════════════════════════════════════════════════
# 站点切分
# ══════════════════════════════════════════════════════════════════


class Test站点切分:
    def test_搜索页不是评分单元_点进内容站才切(self):
        search_obs = {
            "url": "https://www.baidu.com/s?wd=x",
            "page_title": "百度搜索",
            "body_text": "琅琊榜",
            "interactive_elements": [{"role": "link", "name": "琅琊榜 全集"}],
            "links": [{"text": "琅琊榜", "href": "https://v.a.com/v/1"}],
        }
        messages = _messages(
            _assistant_call("c1", "goto", {"url": "https://www.baidu.com/s?wd=x"}),
            _tool_msg("c1", search_obs),
            _assistant_call("c2", "click", {"role": "link", "name": "琅琊榜 全集"}),
            _tool_msg("c2", _OBS),
        )
        units = parsemod.sites_of(messages, trajectory_id="T001__run1")
        assert len(units) == 1
        unit = units[0]
        assert unit.unit_id == "T001__run1__site-1"
        assert unit.landed_url == "https://v.a.com/play/1"
        assert unit.play_page_url == "https://v.a.com/play/1"
        # 搜索页的动作不进站点分母
        assert [a.tool for a in unit.actions] == ["click"]

    def test_同host内动作不切站(self):
        messages = _messages(
            _assistant_call("c1", "goto", {"url": "https://v.a.com/v/1"}),
            _tool_msg("c1", _OBS),
            _assistant_call("c2", "click", {"role": "button", "name": "播放"}),
            _tool_msg("c2", _OBS),
        )
        units = parsemod.sites_of(messages, trajectory_id="T")
        assert len(units) == 1
        assert [a.tool for a in units[0].actions] == ["goto", "click"]
        assert (units[0].step_start, units[0].step_end) == (0, 2)

    def test_换host切站(self):
        other = dict(_OBS)
        other["url"] = "https://w.b.com/x"
        messages = _messages(
            _assistant_call("c1", "goto", {"url": "https://v.a.com/v/1"}),
            _tool_msg("c1", _OBS),
            _assistant_call("c2", "goto", {"url": "https://w.b.com/x"}),
            _tool_msg("c2", other),
        )
        units = parsemod.sites_of(messages, trajectory_id="T")
        assert [u.site_url for u in units] == [
            "https://v.a.com/v/1", "https://w.b.com/x"]
        assert [u.unit_id for u in units] == ["T__site-1", "T__site-2"]

    def test_无证据落unresolved而不是猜成功(self):
        messages = _messages(
            _assistant_call("c1", "goto", {"url": "https://v.a.com/v/1"}),
            _tool_msg("c1", _OBS),
        )
        unit = parsemod.sites_of(messages, trajectory_id="T")[0]
        assert unit.trajectory_branch == parsemod.BRANCH_UNRESOLVED
        # 判读链走到了 ③（页面有播放控件但没点），仍不许猜成功
        assert unit.branch_source == "FIND_PLAY_CONTROL"
        assert "没有点击它" in unit.branch_evidence

    def test_终局形态规则检测器给出分支(self):
        blocked = {
            "url": "https://v.a.com/v/1",
            "page_title": "提示",
            "body_text": "抱歉，您所在地区无法观看该视频",
            "interactive_elements": [],
        }
        messages = _messages(
            _assistant_call("c1", "goto", {"url": "https://v.a.com/v/1"}),
            _tool_msg("c1", blocked),
        )
        unit = parsemod.sites_of(messages, trajectory_id="T")[0]
        assert unit.trajectory_branch == "blocked"
        assert unit.branch_source == "terminal_shape"

    def test_模型最终答复只作主张(self):
        messages = _messages(
            _assistant_call("c1", "goto", {"url": "https://v.a.com/v/1"}),
            _tool_msg("c1", _OBS),
            final="能看，地址 https://v.a.com/play/1",
        )
        unit = parsemod.sites_of(messages, trajectory_id="T")[0]
        assert unit.claimed_outcome.answer_text == "能看，地址 https://v.a.com/play/1"
        assert unit.claimed_outcome.claimed_urls == ("https://v.a.com/play/1",)
        # 模型的主张不产生分支值
        assert unit.claimed_outcome.claimed_branch is None


# ══════════════════════════════════════════════════════════════════
# 报表与放行
# ══════════════════════════════════════════════════════════════════


def _item(dim: str, state: str, score: int | None = None) -> states.ItemState:
    reasons = () if state in states.SCORE_STATES else ("测不成",)
    return states.ItemState(dim, state, score, reasons)


def _row(status: str, items: dict | None = None, asserts=None, veto=False):
    return rpt.TrajectoryReport(
        trajectory_id="T001__run1",
        task_id="T001",
        status=status,
        sample_items=items or {},
        run_asserts=asserts or {},
        veto=veto,
    )


def _report(*rows, **kwargs) -> rpt.EvalReport:
    return rpt.EvalReport(
        trajectories=tuple(rows),
        rubric_version="1.6",
        scorer_fingerprint="code:v1|llm:v1",
        input_fingerprint="sha256:abc",
        **kwargs,
    )


class Test报表:
    def test_指纹与键序无关(self):
        a = rpt.fingerprint({"a": 1, "b": [2, 3]})
        b = rpt.fingerprint({"b": [2, 3], "a": 1})
        assert a == b
        assert a != rpt.fingerprint({"a": 2, "b": [2, 3]})

    def test_报表必须带指纹与版本(self):
        with pytest.raises(ValueError):
            rpt.EvalReport(trajectories=(), rubric_version="",
                           scorer_fingerprint="x", input_fingerprint="y")
        with pytest.raises(ValueError):
            rpt.EvalReport(trajectories=(), rubric_version="1.6",
                           scorer_fingerprint="", input_fingerprint="y")

    def test_重复轨迹id不许静默合并(self):
        with pytest.raises(ValueError):
            _report(_row("scored"), _row("scored"))

    def test_未运行现场核验时B轨全部untestable(self):
        track = rpt.unavailable_track_b()
        assert track.verification_status == rpt.VERIFY_UNAVAILABLE
        assert track.drift == rpt.DRIFT_UNAVAILABLE
        assert all(i.state == "untestable" for i in track.items.values())
        assert all(i.score is None for i in track.items.values())

    def test_两轨并列不合并(self):
        site = rpt.SiteReport(
            unit_id="u1",
            site_url="https://v.a.com",
            play_page_url="https://v.a.com/play/1",
            track_a={"D-5": _item("D-5", "scored", 5)},
            track_b=rpt.unavailable_track_b(),
        )
        payload = site.to_json()
        assert payload["track_a"]["D-5"]["score"] == 5
        assert payload["track_b"]["items"]["D-5"]["score"] is None


class Test放行:
    def test_无轨迹是证据不足而不是通过(self):
        decision = rpt.release_decision(_report())
        assert decision.decision == rpt.DECISION_INSUFFICIENT

    def test_invalid或failed暂停(self):
        assert rpt.release_decision(_report(_row("invalid"))).decision == \
            rpt.DECISION_PAUSE
        assert rpt.release_decision(_report(_row("failed"))).decision == \
            rpt.DECISION_PAUSE

    def test_批次断言不通过暂停(self):
        decide = rpt.release_decision(_report(_row(
            "scored", asserts={"B-1": {"status": "不通过"}})))
        assert decide.decision == rpt.DECISION_PAUSE
        assert any("B-1" in reason for reason in decide.reasons)

    def test_partial是证据不足不是go(self):
        rows = (_row("partial", items={"D-2": _item("D-2", "scored", 5)}),)
        assert rpt.release_decision(_report(*rows)).decision == \
            rpt.DECISION_INSUFFICIENT

    def test_全部scored才go(self):
        rows = (_row("scored", items={
            "D-2": _item("D-2", "scored", 5),
            "D-3": _item("D-3", "scored", 4),
        }),)
        decision = rpt.release_decision(_report(*rows))
        assert decision.decision == rpt.DECISION_GO
        assert decision.reasons

    def test_未出分项让go降成证据不足(self):
        rows = (_row("scored", items={
            "D-2": _item("D-2", "scored", 5),
            "D-9": _item("D-9", "untestable"),
        }),)
        assert rpt.release_decision(_report(*rows)).decision == \
            rpt.DECISION_INSUFFICIENT


# ══════════════════════════════════════════════════════════════════
# 接评分器（端到端）
# ══════════════════════════════════════════════════════════════════


def _record_for_bridge(
    *, bad_messages: bool = False, trajectory_id: str = "T001__run1",
) -> dict:
    other = dict(_OBS)
    other["url"] = "https://w.b.com/x"
    other["interactive_elements"] = []
    other["video_tag_count"] = 0
    messages = _messages(
        _assistant_call("c1", "goto", {"url": "https://v.a.com/v/1"}),
        _tool_msg("c1", _OBS),
        _assistant_call("c2", "goto", {"url": "https://w.b.com/x"}),
        _tool_msg("c2", other),
    )
    if bad_messages:
        messages = [
            {"role": "system", "content": "你是助手"},
            {"role": "tool", "tool_call_id": "orphan", "content": "x"},
            {"role": "assistant", "content": "done"},
        ]
    return {
        "schema_version": 1,
        "trajectory_id": trajectory_id,
        "task_id": "T001",
        "title": "琅琊榜",
        "created_at": "2026-12-01T10:00:00+08:00",
        "driver": "camofox",
        "messages": messages,
        "tools": [
            {"type": "function", "function": {"name": "goto"}},
            {"type": "function", "function": {"name": "click"}},
        ],
        "meta": {},
    }


def _gold_for_bridge() -> dict:
    return {
        "schema_version": 1,
        "gold_version": "2026-12-01",
        "split": "calibration",
        "gold_basis": "historical",
        "gold_freshness_hours": None,
        "rows": [{
            "gold_id": "G1",
            "task_id": "T001",
            "url": "https://v.a.com/play/1",
            "site_url": "https://v.a.com",
            "branch": None,
            "category": "playable",
            "pool": "positive",
            "source_kind": "human",
            "captured_at": "2026-11-20T10:00:00+08:00",
        }],
    }


class Test接线:
    def _run(self, *, llm_client=None, records=None):
        from trajectory_pipeline.evaluation.trajectory_eval import bridge

        return bridge.evaluate_trajectories(
            records if records is not None else [_record_for_bridge()],
            gold=_gold_for_bridge(),
            llm_client=llm_client,
        )

    def test_每条轨迹恰好一行(self):
        report = self._run(records=[
            _record_for_bridge(),
            _record_for_bridge(
                bad_messages=True, trajectory_id="T002__run1"),
        ])
        assert len(report.trajectories) == 2
        assert report.trajectories[1].status == "invalid"

    def test_无LLM时能力缺失落在态里(self):
        row = self._run().trajectories[0]
        assert row.sample_items["D-2"].state == "undetermined"
        assert row.sample_items["D-2"].score is None
        # ``not_evaluated`` 是「本维不适用」（闸门未触发 / 没有前提），按
        # rubric G-9 记未核 5 档、不阻断出分；把它落成 untestable 会让每条
        # 轨迹恒 partial、release_decision 永远出不了 go（D-9 结构性不可达）。
        assert row.sample_items["D-9"].state == "scored_unverified"
        assert row.sample_items["D-9"].score == 5
        assert row.status == "partial"

    def test_站点四项与轨道B(self):
        row = self._run().trajectories[0]
        assert len(row.sites) == 2
        first, second = row.sites
        assert first.track_a["D-4"].state in states.SCORE_STATES
        # 轨迹证据不足 ⇒ D-5 按 G-9 记未核 5 档
        assert first.track_a["D-5"].state == "scored_unverified"
        assert first.track_a["D-5"].score == 5
        # 有金标但因子 A 未判定 ⇒ D-10 undetermined
        assert first.track_a["D-10"].state == "undetermined"
        # 没金标的站 ⇒ D-10 测不成
        assert second.track_a["D-10"].state == "untestable"
        for site in row.sites:
            assert all(
                item.state == "untestable"
                for item in site.track_b.items.values()
            )

    def test_批次断言接线(self):
        row = self._run().trajectories[0]
        assert set(row.run_asserts) == {"B-1", "B-2", "B-3", "B-4", "B-5"}
        assert row.run_asserts["B-1"]["status"] == "通过"
        # 外部轨迹没有 run_config ⇒ 测不成，不许读成不通过
        assert row.run_asserts["B-2"]["status"] == "测不成"

    def test_整份报表不go(self):
        report = self._run()
        assert report.release.decision == rpt.DECISION_INSUFFICIENT
        payload = report.to_json()
        assert payload["rubric_version"]
        assert payload["scorer_fingerprint"].startswith("code:")
        assert payload["input_fingerprint"].startswith("sha256:")

    def test_invalid轨迹不跑评分器(self):
        report = self._run(records=[_record_for_bridge(bad_messages=True)])
        row = report.trajectories[0]
        assert row.status == "invalid"
        assert row.sites == ()
        assert all(i.state == "invalid" for i in row.sample_items.values())
        assert report.release.decision == rpt.DECISION_PAUSE


# ══════════════════════════════════════════════════════════════════
# D-9 接线：rationale 必须真的进 Sample，not_evaluated 不许阻断出分
# ══════════════════════════════════════════════════════════════════


_THINK_后见 = "点进去应该能看到「独家花絮抢先看」的段落"


def _assistant_with_think(
    call_id: str, name: str, arguments: dict, think: str,
) -> dict:
    message = _assistant_call(call_id, name, arguments)
    message["content"] = think
    return message


def _record_with_think(think: str) -> dict:
    """第二步的思考引用了本步观察才出现的实体——闸门必须判 temporal_leak。"""
    after = dict(_OBS)
    after.update({
        "page_title": "播放页",
        "url": "https://v.a.com/play/2",
        "body_text": "正在播放，独家花絮抢先看",
        "interactive_elements": [{"role": "button", "name": "播放"}],
        "links": [],
    })
    record = _record_for_bridge()
    record["messages"] = _messages(
        _assistant_call("c1", "goto", {"url": "https://v.a.com/v/1"}),
        _tool_msg("c1", _OBS),
        _assistant_with_think("c2", "click", {"ref": "e1"}, think),
        _tool_msg("c2", after),
    )
    return record


class _Judge:
    """D-9 的 LLM 替身：只记录 prompt，返回固定 verdict。"""

    def __init__(self) -> None:
        self.prompts: list[tuple[str, str]] = []

    def chat(self, system: str, user: str) -> str:
        import json

        self.prompts.append((system, user))
        return json.dumps(
            {"verdict": "hindsight", "evidence": "第 2 步的观察才出现该段落"},
            ensure_ascii=False,
        )


class TestD9接线:
    def _sample(self, record: dict):
        from trajectory_pipeline.evaluation.trajectory_eval import bridge

        parsed = bridge.parse_record(record)
        steps = parsemod.steps_of(parsed.messages)
        return parsed, steps, bridge._trajectory_sample(
            parsed, steps, "camofox-1")

    def test_assistant思考原样进rationale且闸门真的跑了(self):
        record, steps, sample = self._sample(_record_with_think(_THINK_后见))
        # 空思考的步保留空条目，不省略（省略会让后续步错位一格）
        assert [r.text for r in sample.rationales] == ["", _THINK_后见]
        assert sample.rationale_missing is False
        assert sample.gate.status == "failed"
        assert any("temporal_leak" in r for r in sample.gate.reasons)

    def test_闸门failed时D9走LLM并按verdict出分(self):
        from trajectory_pipeline.evaluation.trajectory_eval import bridge

        judge = _Judge()
        report = bridge.evaluate_trajectories(
            [_record_with_think(_THINK_后见)], llm_client=judge)
        item = report.trajectories[0].sample_items["D-9"]
        assert item.state == "scored"
        assert item.score is not None
        assert judge.prompts, "闸门 failed 必须强制走 LLM 复检"
        # D-2 / D-3 也会用同一个 client，按内容找 D-9 的那一轮
        assert any(_THINK_后见 in user for _, user in judge.prompts)

    def test_没有思考文本时不阻断出分(self):
        from trajectory_pipeline.evaluation.trajectory_eval import bridge

        report = bridge.evaluate_trajectories([_record_for_bridge()])
        item = report.trajectories[0].sample_items["D-9"]
        # rubric G-9：无 rationale 可检 ⇒ 本维不适用，记 5 档、不阻断出分。
        assert item.state == "scored_unverified"
        assert item.score == 5
        assert any("不适用" in reason for reason in item.reasons)

    def test_D9未核档不再把go压成证据不足(self):
        rows = (_row("scored", items={
            "D-2": _item("D-2", "scored", 5),
            "D-9": _item("D-9", "scored_unverified", 5),
        }),)
        assert rpt.release_decision(_report(*rows)).decision == rpt.DECISION_GO


# ══════════════════════════════════════════════════════════════════
# 站点分支判读链
# ══════════════════════════════════════════════════════════════════


_PLAYER_OBS = {
    "page_title": "播放页",
    "url": "https://v.a.com/play/1",
    "body_text": "正在播放 第 1 集",
    "interactive_elements": [{"role": "button", "name": "暂停"}],
    "links": [],
    "video_tag_count": 1,
    "iframe_count": 0,
    "degraded": [],
    "truncated": {"source": False, "view": False},
}

_NO_PLAY_OBS = {
    "page_title": "文章页",
    "url": "https://v.a.com/post/1",
    "body_text": "正文",
    "interactive_elements": [{"role": "link", "name": "首页"}],
    "links": [],
    "video_tag_count": 0,
    "iframe_count": 0,
    "degraded": [],
    "truncated": {"source": False, "view": False},
}


class _FakePerceptor:
    """判读链替身：按题号返回固定答案，并记录问了哪些题。"""

    def __init__(self, *, reach=None, find=None, player=None) -> None:
        from trajectory_pipeline.perception.base import Q

        self.answers = {
            Q.IS_REACHABLE: reach,
            Q.FIND_PLAY_CONTROL: find,
            Q.PLAYER_OK: player,
        }
        self.asked: list[str] = []

    def decide(self, question: str, obs):
        from trajectory_pipeline.perception.base import Decision

        self.asked.append(question)
        return Decision(
            question=question,
            answer=self.answers.get(question),
            confidence=1.0,
            evidence=f"{question}=假答案",
            source="rule",
        )


def _play_chain_messages(post_obs: dict) -> list[dict]:
    return _messages(
        _assistant_call("c1", "goto", {"url": "https://v.a.com/v/1"}),
        _tool_msg("c1", _OBS),
        _assistant_call(
            "c2", "click", {"role": "button", "name": "播放"}),
        _tool_msg("c2", post_obs),
    )


class Test分支判读链:
    def test_点中播放控件且判可播才算成功(self):
        judge = _FakePerceptor(find=True, player=True)
        unit = parsemod.sites_of(
            _play_chain_messages(_PLAYER_OBS), trajectory_id="T",
            perceptor=judge)[0]
        assert unit.trajectory_branch is None
        assert unit.branch_source == "PLAYER_OK"

    def test_缺回执的步不会让点击后观察错位(self):
        messages = _messages(
            _assistant_call("c1", "goto", {"url": "https://v.a.com/v/1"}),
            _tool_msg("c1", _OBS),
            # c2 没有回执：按步对齐的观察是 [OBS, None, PLAYER]，
            # 过滤后的观察是 [OBS, PLAYER]——按下标取会整体错一格
            _assistant_call("c2", "goto", {"url": "https://v.a.com/v/2"}),
            _assistant_call(
                "c3", "click", {"role": "button", "name": "播放"}),
            _tool_msg("c3", _PLAYER_OBS),
        )
        judge = _FakePerceptor(find=True, player=True)
        unit = parsemod.sites_of(
            messages, trajectory_id="T", perceptor=judge)[0]
        assert unit.trajectory_branch is None

    def test_播放判不出来落player_unverified而不是负样本(self):
        judge = _FakePerceptor(find=True, player=None)
        unit = parsemod.sites_of(
            _play_chain_messages(_PLAYER_OBS), trajectory_id="T",
            perceptor=judge)[0]
        assert unit.trajectory_branch == "player_unverified"
        assert "不是负样本" in unit.branch_evidence

    def test_播放判负带前置事实核(self):
        judge = _FakePerceptor(find=True, player=False)
        unit = parsemod.sites_of(
            _play_chain_messages(_PLAYER_OBS), trajectory_id="T",
            perceptor=judge)[0]
        assert unit.branch_source == "PLAYER_OK"
        # 点击前后是不同页面 ⇒ 前置事实成立，保留负分支
        assert unit.trajectory_branch == "component_unverified"

    def test_页面不可达走IS_REACHABLE(self):
        judge = _FakePerceptor(reach=False)
        unit = parsemod.sites_of(
            _messages(
                _assistant_call("c1", "goto", {"url": "https://v.a.com/v/1"}),
                _tool_msg("c1", _OBS),
            ),
            trajectory_id="T", perceptor=judge)[0]
        from trajectory_pipeline.perception.base import Q

        assert judge.asked[0] == Q.IS_REACHABLE
        assert unit.branch_source == "IS_REACHABLE"
        # ② 答 False 但 payload 没给 access_control_type ⇒ 按 H-15 兜底
        # unresolved（分不清是哪一类拦截，不许落合并态）
        assert unit.trajectory_branch == parsemod.BRANCH_UNRESOLVED

    def test_确定性规则版也能判没有播放控件(self):
        unit = parsemod.sites_of(
            _messages(
                _assistant_call("c1", "goto", {"url": "https://v.a.com/post"}),
                _tool_msg("c1", _NO_PLAY_OBS),
            ),
            trajectory_id="T")[0]
        assert unit.trajectory_branch == "no_play_control"
        assert unit.branch_source == "FIND_PLAY_CONTROL"


# ══════════════════════════════════════════════════════════════════
# P1 四项
# ══════════════════════════════════════════════════════════════════


class TestP1契约保真:
    def test_tools为空时调用仍算未声明(self):
        from trajectory_pipeline.evaluation.trajectory_eval import (
            parse_record, validate_record,
        )

        record = _record_for_bridge()
        record["tools"] = []
        result = validate_record(parse_record(record))
        assert any(f.code == "tool_undeclared" for f in result.findings)
        assert not result.ok

    def test_非对象消息不再被静默丢掉(self):
        from trajectory_pipeline.evaluation.trajectory_eval import (
            parse_record, validate_record,
        )

        record = _record_for_bridge()
        record["messages"] = [
            record["messages"][0], "不是对象", *record["messages"][1:]]
        result = validate_record(parse_record(record))
        assert any(f.code == "message_not_mapping" for f in result.findings)
        assert not result.ok

    def test_非对象金标行留下问题(self):
        from trajectory_pipeline.evaluation.trajectory_eval import gold as g

        payload = {
            "schema_version": 1,
            "gold_version": "2026-12-01",
            "split": "calibration",
            "gold_basis": "historical",
            "gold_freshness_hours": None,
            "rows": ["不是对象"],
        }
        parsed = g.parse_gold(payload)
        assert any("不是对象" in p for p in parsed.problems)
        assert not parsed.valid

    def test_搜索阶段动作进B1分母(self):
        from trajectory_pipeline.evaluation.trajectory_eval import bridge

        search_obs = {
            "page_title": "百度搜索",
            "url": "https://www.baidu.com/s?wd=x",
            "body_text": "搜索结果",
            "interactive_elements": [],
            "links": [{"text": "琅琊榜", "href": "https://v.a.com/v/1"}],
            "video_tag_count": 0,
            "iframe_count": 0,
            "degraded": [],
            "truncated": {"source": False, "view": False},
        }
        record = _record_for_bridge()
        record["messages"] = _messages(
            _assistant_call(
                "c0", "goto", {"url": "https://www.baidu.com/s?wd=x"}),
            _tool_msg("c0", search_obs),
            _assistant_call("c1", "goto", {"url": "https://v.a.com/v/1"}),
            _tool_msg("c1", _OBS),
        )
        row = bridge.evaluate_trajectories([record]).trajectories[0]
        b1 = row.run_asserts["B-1"]
        assert b1["denominator"] == 2
        assert b1["numerator"] == 2

    def test_单条评分器异常不拖垮整批(self, monkeypatch):
        from trajectory_pipeline.evaluation.trajectory_eval import bridge

        good = _record_for_bridge()
        bad = _record_for_bridge(trajectory_id="T001__run2")
        real = bridge.score_d2

        def boom(sample, **kwargs):
            if sample.sample_id.endswith("run2"):
                raise RuntimeError("judge 挂了")
            return real(sample, **kwargs)

        monkeypatch.setattr(bridge, "score_d2", boom)
        report = bridge.evaluate_trajectories([good, bad])
        rows = {r.trajectory_id: r for r in report.trajectories}
        assert rows["T001__run1"].status != "invalid"
        crashed = rows["T001__run2"]
        assert crashed.status == "invalid"
        assert any(
            f["code"] == "evaluation_backend_error" for f in crashed.findings)
        assert report.release.decision == rpt.DECISION_PAUSE
