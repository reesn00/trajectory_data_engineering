"""Client factories shared by CLI and in-process collection."""
from __future__ import annotations

from typing import Any

from trajectory_pipeline.executor.agent_loop import AgentBackend, AgentBudget


def make_rationale_writer(breaker=None, *, config=None):
    """构造 rationale 生成器。**没有可用后端时返回 ``(None, 原因)``。**

    ``None`` 的含义是「这一步没长出来」，不是「跑过了且没问题」——
    组装期据此把闸门记 ``not_run``。**绝不静默合成一段占位文字**：
    那会让闸门跑在一段没人写过的文本上，结论全部失真。

    这里 ``return None`` 而 ``raise`` 是刻意的，与 ``--perceptor auto``
    的口径一致：W1 规则版批次必须在没有后端的机器上能跑通。
    **但原因必须带回来**——只返回 ``None`` 而不说是为什么，
    就会重现「能力不可用」那个症状：报表上只看到闸门全批
    ``not_run``，没人知道是没配后端还是代码坏了。

    ``breaker`` 是**批次级**熔断器（H-31）——writer 的调用同样会吃 401，
    而 all80 那批的 rationale 就是 401 期间写的。
    """
    try:
        from trajectory_pipeline.llm.client import LLMClient, LLMConfig
        from trajectory_pipeline.rationale import writer as rationale_writer
    except ImportError as exc:
        return None, f"import 失败 {type(exc).__name__}: {exc}"
    try:
        cfg = config if config is not None else LLMConfig.from_env()
    except Exception as exc:                     # 未配齐或配置不合法
        return None, f"LLM 后端不可用 {type(exc).__name__}: {exc}"

    client = LLMClient(cfg, breaker=breaker)
    # 写动机与写反思**各用一个客户端**（P0-1/P0-4）：搜索阶段两次补记
    # 与分类并发（``asyncio.to_thread``），共用客户端会让 ``last_*``
    # 账本读数互相覆盖——账上就会把一个调用的耗时/ token 记到另一个上。
    #
    # ⚠️ **两个客户端共享同一个熔断器**（H-31）：它们打的是**同一个
    # 后端**⇒ 同一个 key 坏了就是两个都坏 ⇒ 分开熔断等于让 401 从
    # writer 那条路继续漏出去。
    reflect_client = LLMClient(cfg, breaker=breaker)

    def _stat(client_: LLMClient) -> dict[str, Any]:
        """把**刚刚那次**调用折成 ``llm_calls[]`` 的一行（不含 caller/时间）。

        公共字段取自 :func:`trajectory_pipeline.llm.client.call_ledger_fields`
        ——与感知层 / 精炼**同一份口径**（各自抄一遍早晚会漂）。
        """
        from trajectory_pipeline.llm.client import call_ledger_fields

        return {"model": cfg.model, **call_ledger_fields(client_)}

    def write(**kw):
        """薄适配：把 :class:`WriteResult` 折成 P1 里落盘的形状。

        **三态原样透传**（靠 ``WriteResult.to_json``）：``written`` 带
        ``rationale`` 文本；``unavailable`` / ``empty`` 的 ``rationale`` 是
        ``None`` 并带 ``reason``——**文本位置留空**，因为「模型这轮没说话」
        与「有文本但被红线拒写」在下游必须分得开（前者不该进负样本池，
        后者更不该）。这里不做任何判定：**闸门在组装期跑**。

        ``write.last_call`` 是本次调用的成本读数，由 orchestrator 在
        调用返回后读走并落进 ``RunRecord.llm_calls``——写在这里而不是
        让 :class:`WriteResult` 直接带 caller，是因为 caller 是调用点的
        语义（搜索页 / 站点步 / 中间页），writer 自己不知道。
        """
        result = rationale_writer.write_one(client, **kw)
        write.last_call = _stat(client)   # type: ignore[attr-defined]
        return result.to_json()

    def reflect(**kw):
        """终局反思入口（INC46）。落 unit 级 ``reflection`` 键。

        与 ``write`` **同形状**（都是 :meth:`WriteResult.to_json`），
        于是 P1 里的 ``reflection`` 与 ``steps[i].rationale`` 同构，
        组装期用同一套代码读。

        挂成属性而不是让 ``write`` 自己分派：逐步入口的 kwargs 里没有
        能区分「这是第几步」的东西，靠参数嗅探去分派等于把两个语义
        不同的调用塞进一个签名，而「本步观察能不能喂」正是 INC46 要
        钉死的那条区别。
        """
        result = rationale_writer.write_reflection(reflect_client, **kw)
        reflect.last_call = _stat(reflect_client)  # type: ignore[attr-defined]
        return result.to_json()

    def close() -> None:
        client.close()
        reflect_client.close()

    write.last_call = {}                # type: ignore[attr-defined]
    reflect.last_call = {}              # type: ignore[attr-defined]
    write.reflect = reflect             # type: ignore[attr-defined]
    write.close = close                 # type: ignore[attr-defined]
    write.model = cfg.model             # type: ignore[attr-defined]
    return write, ""


def make_agent_backend(breaker=None, budget=None, *, config=None):
    """组装 agent 模式的后端四件套。**没有可用后端时返回 ``(None, 原因)``**。

    与 :func:`_make_rationale_writer` 同款形状：不说原因的话，报表上只看
    到这批「没灰度」，没人知道是没配后端还是代码坏了（能力不可用
    必须说出来，理由见 :func:`_describe_rationale`）。

    ⚠️ 它立在**本文件**而不是 ``executor`` 里：:class:`AgentBackend` 装的是
    LLM 客户端与 llm 侧的解析器，而 ``executor`` 不 import ``llm``
    （01-架构总览 L26-50）。本文件是唯一能同时看见两边的边界层——
    ``_make_rationale_writer`` 也是为了同一条边而活在这里。

    ``breaker`` 是**批次级**熔断器（H-31）。⚠️ **升配后端用自己那个**：
    它是**另一台机器另一份凭据**——主后端 401 不代表升配也坏了
    （把两个后端塞进同一个熔断器 ⇒ 主后端一坏就连升配一起掐死）。
    """
    try:
        from trajectory_pipeline.llm import schema_parse
        from trajectory_pipeline.llm.client import LLMClient, LLMConfig
    except ImportError as exc:
        return None, f"import 失败 {type(exc).__name__}: {exc}"
    try:
        cfg = config if config is not None else LLMConfig.from_env()
    except Exception as exc:                     # 未配齐或配置不合法
        return None, f"{type(exc).__name__}: {exc}"
    try:
        # §3.5 G2（A2a-4）：升配三键全没配 → None（无升配，不 fail）；
        # 配了一半 → LLMUnavailable，与主后端同一条「缺件即报错」纪律——
        # 静默当无升配处理，那一半配置就成了没人读的尸体。
        esc_cfg = LLMConfig.escalate_from_env(base=cfg)
    except Exception as exc:
        return None, f"升配后端配置不合法：{type(exc).__name__}: {exc}"

    return (
        AgentBackend(
            client=LLMClient(cfg, breaker=breaker),
            # 与 :func:`agent_loop` docstring 里点名的生产侧解析器同款：
            # 剥 ``<think>`` → 抠 JSON。解析器**注入**而不是在 executor
            # 里 import，是为了让格式契约（schema）留在 loop 侧、
            # 文本解析留在 llm 侧（见 agent_loop 模块 docstring）。
            json_of=lambda raw: schema_parse.extract_json(
                schema_parse.strip_think(raw)
            ),
            escalate=LLMClient(esc_cfg) if esc_cfg is not None else None,
            budget=budget if budget is not None else AgentBudget(),
        ),
        "",
    )
