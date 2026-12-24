from __future__ import annotations

from trajectory_pipeline.executor.orchestrator import RunConfig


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
