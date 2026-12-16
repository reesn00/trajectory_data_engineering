from __future__ import annotations

from trajectory_pipeline.executor.batch import agent_budget

import pytest

from trajectory_pipeline.executor.agent_loop import AgentBudget
from trajectory_pipeline.executor.orchestrator import RunConfig




class Test缺省交付默认值:
    def test_不给max_steps就用AgentBudget默认(self):
        b = agent_budget(None)
        assert b == AgentBudget()
        assert b.max_steps == 22 and b.max_llm_calls == 33



class Test显式给值:
    def test_步数与llm_calls联动(self):
        b = agent_budget(12)
        assert b.max_steps == 12
        # 12 × 1.5 = 18：**不是沿用 12**。沿用会让「步数还有、模型调不动」
        assert b.max_llm_calls == 18

    def test_联动关系与默认值同源(self):
        assert agent_budget(AgentBudget().max_steps) == AgentBudget()

    def test_奇数步数向下取整不越界(self):
        b = agent_budget(3)
        assert b.max_llm_calls == 4  # int(4.5) = 4


class Test非法值:
    @pytest.mark.parametrize("bad", [0, -1, -8])
    def test_非正数报错(self, bad):
        with pytest.raises(ValueError, match="正数"):
            agent_budget(bad)


class Test落进run_config:
    def test_agent_max_steps缺省是None而不是22(self):
        # None = 未显式指定；22 = 本批次显式要求默认步数，两者必须可区分。
        assert RunConfig().agent_max_steps is None

    def test_显式值原样落盘(self):
        cfg = RunConfig(agent_max_steps=12)
        assert cfg.agent_max_steps == 12
        # run_config 是 asdict(cfg)：键必须在，否则读档人看不出这批给了几
        import dataclasses

        assert dataclasses.asdict(cfg)["agent_max_steps"] == 12
