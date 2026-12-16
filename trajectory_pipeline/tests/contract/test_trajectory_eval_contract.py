"""模型轨迹评估的**数据契约测试**（设计方案 14 §1 / §2 / §3）。

这里钉的是**不变式**，不是行为细节：

1. `TrajectoryRecord` 的必填字段与消息配对——**结构错误是 fatal，缺观察不是**；
2. 金标 schema 的封闭集与匹配规则——**只允许唯一命中**，``branch=None`` 是成功；
3. 六态与轨迹级状态的**允许取值**——不落分的项不许有分数，且必须写清原因。

行为细节（反向解析、报表、评分器接线）在 ``tests/unit/test_trajectory_eval.py``。
"""

from __future__ import annotations

import pytest

from trajectory_pipeline.evaluation.trajectory_eval import gold as goldmod
from trajectory_pipeline.evaluation.trajectory_eval import record as rec
from trajectory_pipeline.evaluation.trajectory_eval import states

# ── 语料 ──────────────────────────────────────────────────────────

_TOOLS = (
    {"type": "function", "function": {"name": "goto", "parameters": {}}},
    {"type": "function", "function": {"name": "click", "parameters": {}}},
)


def _call(call_id: str, name: str = "goto", arguments: str = '{"url":"https://a.com"}') -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _record(messages=None, **overrides) -> dict:
    base = {
        "schema_version": 1,
        "trajectory_id": "T001__run1",
        "task_id": "T001",
        "title": "琅琊榜",
        "created_at": "2026-12-01T10:00:00+08:00",
        "driver": "camofox",
        "messages": messages
        if messages is not None
        else [
            {"role": "system", "content": "你是助手"},
            {"role": "user", "content": "找琅琊榜"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [_call("c1")],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "（本步没有取到页面内容）"},
            {"role": "assistant", "content": "找到了：https://a.com/v/1"},
        ],
        "tools": list(_TOOLS),
        "meta": {},
    }
    base.update(overrides)
    return base


def _codes(raw: dict) -> set[str]:
    return set(rec.validate_record(rec.parse_record(raw)).codes())


def _fatal_codes(raw: dict) -> set[str]:
    return {f.code for f in rec.validate_record(rec.parse_record(raw)).fatal}


def _row(**overrides) -> dict:
    base = {
        "gold_id": "G0001",
        "task_id": "T001",
        "url": "https://a.com/v/1",
        "site_url": "https://a.com",
        "branch": None,
        "category": "playable",
        "pool": "positive",
        "source_kind": "human",
        "captured_at": "2026-11-20T10:00:00+08:00",
    }
    base.update(overrides)
    return base


def _gold(rows=None, **overrides) -> dict:
    base = {
        "schema_version": 1,
        "gold_version": "2026-12-01",
        "split": "calibration",
        "gold_basis": "historical",
        "gold_freshness_hours": None,
        "rows": [_row()] if rows is None else rows,
    }
    base.update(overrides)
    return base


# ══════════════════════════════════════════════════════════════════
# 1. TrajectoryRecord
# ══════════════════════════════════════════════════════════════════


class Test轨迹记录:
    def test_合法轨迹没有fatal(self):
        result = rec.validate_record(rec.parse_record(_record()))
        assert result.ok, result.codes()

    def test_parse不抛且缺字段按空值保留(self):
        parsed = rec.parse_record({})
        assert parsed.trajectory_id == ""
        assert parsed.messages == ()
        # 校验必须报出来，而不是静默补默认值
        assert "trajectory_id_absent" in _fatal_codes({})

    @pytest.mark.parametrize(
        "overrides, code",
        [
            ({"schema_version": 2}, "schema_version_unsupported"),
            ({"trajectory_id": ""}, "trajectory_id_absent"),
            ({"driver": "", "tool_surface": ""}, "driver_surface_absent"),
        ],
    )
    def test_必填字段缺失是fatal(self, overrides, code):
        assert code in _fatal_codes(_record(**overrides))

    @pytest.mark.parametrize(
        "overrides, code",
        [
            ({"task_id": ""}, "task_id_absent"),
            ({"title": ""}, "title_absent"),
            ({"created_at": ""}, "created_at_absent"),
        ],
    )
    def test_身份与元数据缺失不是fatal(self, overrides, code):
        """缺 title / task_id 只让相关评分项测不成，不判整条轨迹作废。"""
        codes = _codes(_record(**overrides))
        assert code in codes
        assert code not in _fatal_codes(_record(**overrides))

    def test_driver与tool_surface冲突是fatal(self):
        raw = _record(driver="camofox", tool_surface="obscura-1")
        assert "driver_surface_conflict" in _fatal_codes(raw)

    def test_未知driver是fatal而不是回落默认面(self):
        assert "driver_unknown" in _fatal_codes(_record(driver="chromium"))

    def test_工具面由driver折算(self):
        record = rec.parse_record(_record(driver="camofox"))
        assert record.surface == "camofox-1"


class Test消息子契约:
    def test_system_与_user_各恰好一条(self):
        raw = _record(messages=[
            {"role": "system", "content": "a"},
            {"role": "system", "content": "b"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "done"},
        ])
        assert "system_message_count" in _fatal_codes(raw)

    def test_末条assistant仍带tool_calls是fatal(self):
        raw = _record(messages=[
            {"role": "system", "content": "a"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [_call("c1")]},
            {"role": "tool", "tool_call_id": "c1", "content": "obs"},
        ])
        assert "final_assistant_has_tool_calls" in _fatal_codes(raw)

    def test_孤儿回执是fatal(self):
        raw = _record(messages=[
            {"role": "system", "content": "a"},
            {"role": "user", "content": "u"},
            {"role": "tool", "tool_call_id": "nope", "content": "obs"},
            {"role": "assistant", "content": "done"},
        ])
        assert "orphan_tool_receipt" in _fatal_codes(raw)

    def test_重复tool_call_id是fatal(self):
        raw = _record(messages=[
            {"role": "system", "content": "a"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [_call("c1")]},
            {"role": "tool", "tool_call_id": "c1", "content": "obs"},
            {"role": "assistant", "content": "", "tool_calls": [_call("c1")]},
            {"role": "tool", "tool_call_id": "c1", "content": "obs"},
            {"role": "assistant", "content": "done"},
        ])
        assert "duplicate_tool_call_id" in _fatal_codes(raw)

    def test_未声明的工具是fatal(self):
        raw = _record(messages=[
            {"role": "system", "content": "a"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "",
             "tool_calls": [_call("c1", name="execute_shell_command")]},
            {"role": "tool", "tool_call_id": "c1", "content": "obs"},
            {"role": "assistant", "content": "done"},
        ])
        assert "tool_undeclared" in _fatal_codes(raw)

    def test_arguments不可解析是fatal(self):
        raw = _record(messages=[
            {"role": "system", "content": "a"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "",
             "tool_calls": [_call("c1", arguments="{not json")]},
            {"role": "tool", "tool_call_id": "c1", "content": "obs"},
            {"role": "assistant", "content": "done"},
        ])
        assert "arguments_not_object" in _fatal_codes(raw)

    def test_一次assistant最多一个tool_call(self):
        raw = _record(messages=[
            {"role": "system", "content": "a"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "",
             "tool_calls": [_call("c1"), _call("c2")]},
            {"role": "tool", "tool_call_id": "c1", "content": "obs"},
            {"role": "tool", "tool_call_id": "c2", "content": "obs"},
            {"role": "assistant", "content": "done"},
        ])
        assert "multiple_tool_calls" in _fatal_codes(raw)

    def test_没有回执不是fatal(self):
        """缺观察按 G-9 记「未核」，不许把整条轨迹判成不可评。"""
        raw = _record(messages=[
            {"role": "system", "content": "a"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [_call("c1")]},
            {"role": "assistant", "content": "done"},
        ])
        assert "tool_call_without_receipt" in _codes(raw)
        assert "tool_call_without_receipt" not in _fatal_codes(raw)

    def test_最终答复为空不是fatal(self):
        raw = _record(messages=[
            {"role": "system", "content": "a"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": ""},
        ])
        assert "final_answer_empty" in _codes(raw)
        assert "final_answer_empty" not in _fatal_codes(raw)


# ══════════════════════════════════════════════════════════════════
# 2. 金标 schema
# ══════════════════════════════════════════════════════════════════


class Test金标schema:
    def test_合法金标(self):
        parsed = goldmod.parse_gold(_gold())
        assert parsed.valid, parsed.problems
        assert parsed.rows[0].valid

    def test_branch为null是成功(self):
        row = goldmod.parse_gold(_gold()).rows[0]
        assert row.branch is None
        assert row.branch_or_success == "success"

    def test_branch键缺失不是成功(self):
        raw_row = _row()
        raw_row.pop("branch")
        parsed = goldmod.parse_gold(_gold(rows=[raw_row]))
        assert not parsed.rows[0].valid
        assert any("branch 键缺失" in p for p in parsed.rows[0].problems)

    def test_空串branch不是成功(self):
        parsed = goldmod.parse_gold(_gold(rows=[_row(branch="")]))
        assert not parsed.rows[0].valid

    @pytest.mark.parametrize(
        "overrides",
        [
            {"category": "video_site"},
            {"pool": "negative_pool"},
            {"source_kind": "agent"},
            {"branch": "maybe_playable"},
            {"captured_at": "2026-11-20T10:00:00"},
        ],
    )
    def test_封闭集与时间基准(self, overrides):
        parsed = goldmod.parse_gold(_gold(rows=[_row(**overrides)]))
        assert not parsed.rows[0].valid, overrides

    @pytest.mark.parametrize(
        "overrides",
        [
            {"split": "train"},
            {"gold_basis": "mixed"},
            {"schema_version": 2},
            {"gold_version": ""},
        ],
    )
    def test_文件级问题让整份金标不成立(self, overrides):
        assert not goldmod.parse_gold(_gold(**overrides)).valid

    def test_gold_id重复(self):
        parsed = goldmod.parse_gold(_gold(rows=[_row(), _row()]))
        assert not parsed.rows[1].valid

    def test_observation_expected默认真(self):
        assert goldmod.parse_gold(_gold()).rows[0].observation_expected is True

    def test_负样本池可显式关掉观察期望(self):
        parsed = goldmod.parse_gold(
            _gold(rows=[_row(pool="negative", observation_expected=False)]))
        assert parsed.rows[0].observation_expected is False


class Test金标匹配:
    def _gold(self):
        return goldmod.parse_gold(_gold(rows=[
            _row(gold_id="G1", url="https://a.com/v/1?x=1", site_url="https://a.com"),
            _row(gold_id="G2", url="https://b.com/v/2", site_url="https://b.com"),
        ]))

    def test_url精确命中优先(self):
        hit = goldmod.match_gold(
            self._gold(), task_id="T001", url="https://a.com/v/1?x=1",
            site_url="https://a.com")
        assert hit.state == goldmod.MATCHED
        assert hit.basis == "url"
        assert hit.row.gold_id == "G1"

    def test_site_url二级命中(self):
        hit = goldmod.match_gold(
            self._gold(), task_id="T001", url="https://a.com/other",
            site_url="https://b.com")
        assert hit.state == goldmod.MATCHED
        assert hit.basis == "site_url"
        assert hit.row.gold_id == "G2"

    def test_host加path归一命中(self):
        hit = goldmod.match_gold(
            self._gold(), task_id="T001", url="https://a.com/v/1/",
            site_url="https://a.com/none")
        assert hit.state == goldmod.MATCHED
        assert hit.basis == "host_path"

    def test_零命中也绝不跨任务借(self):
        hit = goldmod.match_gold(
            self._gold(), task_id="T999", url="https://a.com/v/1?x=1")
        assert hit.state == goldmod.GOLD_UNMATCHED
        assert hit.row is None

    def test_多项命中是ambiguous而不是挑一个(self):
        gold = goldmod.parse_gold(_gold(rows=[
            _row(gold_id="G1", url="https://a.com/v/1", site_url="https://a.com"),
            _row(gold_id="G2", url="https://a.com/v/2", site_url="https://a.com"),
        ]))
        hit = goldmod.match_gold(gold, task_id="T001", url="https://a.com")
        assert hit.state == goldmod.GOLD_AMBIGUOUS
        assert hit.row is None
        assert set(hit.candidates) == {"G1", "G2"}

    def test_金标文件不成立时不可匹配(self):
        gold = goldmod.parse_gold(_gold(split="train"))
        hit = goldmod.match_gold(gold, task_id="T001", url="https://a.com/v/1")
        assert hit.state == goldmod.GOLD_UNMATCHED
        assert not hit.usable


# ══════════════════════════════════════════════════════════════════
# 3. 六态状态机
# ══════════════════════════════════════════════════════════════════


class Test六态:
    def test_六态全集固定(self):
        assert states.STATES == (
            "scored",
            "scored_unverified",
            "undetermined",
            "untestable",
            "arbitration",
            "invalid",
        )
        assert states.SCORE_STATES == frozenset({"scored", "scored_unverified"})

    @pytest.mark.parametrize(
        "state", ["undetermined", "untestable", "arbitration", "invalid"])
    def test_不落分的态不许带分数(self, state):
        with pytest.raises(ValueError):
            states.ItemState("D-4", state, score=3, reasons=("x",))

    @pytest.mark.parametrize(
        "state", ["undetermined", "untestable", "arbitration", "invalid"])
    def test_不落分的态必须写原因(self, state):
        with pytest.raises(ValueError):
            states.ItemState("D-4", state)

    def test_scored_unverified只允许45档(self):
        states.ItemState("D-10", "scored_unverified", 4, ("未核",))
        states.ItemState("D-10", "scored_unverified", 5, ("未核",))
        with pytest.raises(ValueError):
            states.ItemState("D-10", "scored_unverified", 3, ("未核",))

    def test_分数范围(self):
        with pytest.raises(ValueError):
            states.ItemState("D-4", "scored", 6, ())
        with pytest.raises(ValueError):
            states.ItemState("D-4", "scored", True, ())

    def test_判定优先级(self):
        assert states.decide_state(fatal=True, arbitration=True) == "invalid"
        assert states.decide_state(arbitration=True, testable=False) == "arbitration"
        assert states.decide_state(testable=False, backend_ok=False) == "untestable"
        assert states.decide_state(backend_ok=False, unverified=True) == "undetermined"
        assert states.decide_state(unverified=True) == "scored_unverified"
        assert states.decide_state() == "scored"

    def test_verdict映射(self):
        class V:
            def __init__(self, kind, score=None, reasons=()):
                self.kind = kind
                self.score = score
                self.reasons = tuple(reasons)

        assert states.item_of_verdict("D-4", V("scored", 4)).state == "scored"
        assert states.item_of_verdict(
            "D-10", V("scored_unverified", 4)).state == "scored_unverified"
        assert states.item_of_verdict(
            "D-3", V("undetermined", None, ("llm",))).state == "undetermined"
        assert states.item_of_verdict(
            "D-9", V("not_evaluated", 5, ("无 rationale",))).state == "untestable"
        # 契约外 kind 不猜
        assert states.item_of_verdict("D-4", V("weird", 3)).state == "undetermined"
        # scored_unverified 越界分数不照抄
        assert states.item_of_verdict(
            "D-10", V("scored_unverified", 3)).state == "undetermined"


class Test轨迹级状态:
    def _item(self, dim, state, score=None):
        reasons = () if state in states.SCORE_STATES else ("测不成",)
        return states.ItemState(dim, state, score, reasons)

    def test_fatal优先(self):
        assert states.trajectory_status([], fatal=True) == "invalid"

    def test_有仲裁项就是仲裁(self):
        items = [self._item("D-4", "scored", 4), self._item("D-6", "arbitration")]
        assert states.trajectory_status(items, required=("D-4",)) == "arbitration"

    def test_D5或D10的1档是failed(self):
        items = [self._item("D-4", "scored", 5), self._item("D-5", "scored", 1)]
        assert states.trajectory_status(items) == "failed"
        # 未核的 4 档不触发一票否决
        items = [self._item("D-10", "scored_unverified", 4)]
        assert states.trajectory_status(items) == "scored"

    def test_必需项没出分是partial而不是通过(self):
        items = [self._item("D-4", "scored", 5), self._item("D-6", "untestable")]
        assert states.trajectory_status(
            items, required=("D-4", "D-6")) == "partial"
        assert states.trajectory_status(
            items) == "partial"  # 不带 required 时也要求全部出分

    def test_必需项全出分是scored(self):
        items = [self._item("D-4", "scored", 5),
                 self._item("D-6", "scored_unverified", 4)]
        assert states.trajectory_status(items, required=("D-4", "D-6")) == "scored"
