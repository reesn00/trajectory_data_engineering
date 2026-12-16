"""P3 训练视图——把 P2 单条样本渲染成训练框架可读的三份形态。

三份视图各管一件事
------------------

``messages.json``
    通用 ``{"role", "content"}`` 序列。任何 chat 框架都能吃，
    **不做工具调用的强绑定**——它是保底形态，训练框架不认识
    ``tool_calls`` 时退回读它。
``openai.json``
    OpenAI function-calling 形态：assistant 带 ``tool_calls``，
    观察是独立的 ``role: "tool"`` 消息，靠 ``tool_call_id`` 关联。
``meta.json``
    元数据：来源存档、闸门状态、降级标记、outcome、可回放性自查。
    **训练代码不看它，但人工复核与批次筛选必须看它**。

输入是 **P2 的 JSON dict**，不是 :class:`~trajectory_pipeline.assembler.schema.Sample`
——与 ``schema.py`` 读 P1 同款纪律：**交接面是格式，不是对象**。
理由：P2 便宜、P3 更便宜，重建一批 P3 必须能脱离 ``executor`` 与
``builder`` 的当前版本独立完成。

六条判断，都是「看起来可以随便选、选错就静默毁训练数据」的那种
--------------------------------------------------------------------

1. **观察是 ``role: "tool"``，不是 ``role: "user"``。**
   ``tool_call_id`` 让模型学到「这条观察是对**那个**动作的回应」。
   退成 user 消息就把关联抹平了，而关联正是 agent 轨迹的训练信号。

2. **``origin == "infrastructure"`` 的步整步不进消息视图。**
   ``new_tab`` / ``close_tab``（2026-10-16 路径 B/C 补的外链校验开合）
   是执行器自己的会话管理动作，模型永远不该输出它们。
   早先口径是「保留在动作流里，只从工具声明里滤掉」，理由是可回放——
   但训练视图的任务是教模型**它该做的动作**：让模型看到一条它永远
   不会发、也不该发的 assistant ``tool_calls``，就是教它输出越权动作
   （2026-10-15 拍板反转）。可回放的完整动作流仍在 P2 的
   ``six.actions`` 里原样留着，消息视图按 :func:`_visible_steps`
   **整步跳过**（动作连同它的观察与思考），``meta`` 的
   ``infrastructure_actions`` 留痕。工具声明侧照旧由
   :meth:`ToolSpec.visible_to_model` 唯一决定。

3. **``click`` 的语义目标并进 ``arguments``。**
   ``ActionView`` 是 ``{tool, params, target, origin}`` 四字段，而
   function-calling 的 ``arguments`` 是**一个平铺的键空间**。所以
   ``target`` 的两个槽平铺进 ``arguments``（obscura 面是 ``{tag, label}``、
   aria 面（camoufox / camofox）是 ``{role, name}``——P4 起键名跟着方言走，见
   :func:`~trajectory_pipeline.toolcatalog.dialect_of`），
   而不是塞进一个嵌套字段——后者会让训练出来的模型学会
   往 ``arguments.target.<槽>`` 里填，而真实 API 要的是平铺。
   **落盘时再序列化成 JSON 字符串**（协议里 ``function.arguments`` 是
   string，不是 dict），见 :func:`_arguments_json`（方案 23 R3-4）。

4. **空 ``user_prompt`` **不发** user 消息，并在 meta 记缺件。**
   这与 :mod:`~trajectory_pipeline.assembler.observation_view` 的
   「空的就是空的，空本身是信号」**方向相反，理由必须写下来**：
   观察为空是**合法事实**（页面上确实什么都没有），而用户一句话都不说
   **不是合法事实**——用户开口就是一句诉求。手工路径下它为空是
   **没采到**，发一条空 user 消息会教模型「用户可以什么都不说」。

5. **降级样本照常渲染，但 ``meta`` 必须显眼。**
   ``degraded_from`` 非空的样本是真实数据，只是缺件；因为降级就
   拒绝渲染等于把一半数据扔了，因为降级就静默渲染等于让缺件不可见。

6. **``rationales`` 与动作逐步对齐，缺失就是缺失。**
   第 ``i`` 条只配第 ``i`` 个动作（2026-10-10 改，原为「整条一条、
   只挂第一步」）。某一步没写成时**该步没有思考段**，而整条一条都没写成时
   meta 记 ``rationale_missing``——「流水线没长出来」与「模型这轮没说话」
   的区分靠这个标记（与 :class:`GateMark` 的 ``not_run`` 同一思路）。
   **绝不补占位文字**：编一段思考会直接污染 CoT SFT。
   查找按 ``step_index`` 建字典（2026-10-15 改），不按列表位置——
   ``align_rationales`` 产出的是**稀疏**序列（中间步没写成就跳号），
   按位置取会在缺一条时整体串位，串位的思考会被时序核查当成幻觉。

7. **每条轨迹以面向用户的答复收尾。**
   动作流结束后确定性合成一条**没有 ``tool_calls`` 的 assistant 消息**
   （:func:`_closing_text` → :func:`assembler.closing.closing_for_run`）：
   内容只从**任务级结论**（裁定 ②：末条结论）与 ``site_outcomes`` 里的
   站点结论（分支 → 原因词表
   :data:`~assembler.closing.CLOSING_DISPOSITION`）派生，加上
   ``reflection.rationale.conclusion``，不编新事实。没有收尾的轨迹
   会教模型「发完最后一个动作就结束」，而真实的助手行为是对用户有个交代
   （2026-10-15 拍板补入——此前 302/304 条样本全部以动作终结）。
   **2026-11-02（方案 23 R2）**：文本改成「成功给网址 / 失败给已排除站点
   与原因」，**分支枚举名与分支计数不进语料**；词表与模板在
   :mod:`assembler.closing`，与 T 共用一份（两段投影必须一致）。
   **2026-11-03（re-base 到 per-Run）**：收尾是**整条轨迹**的（不再是
   「一个决策单元」的），与 T 说的是**同一句话**。
   **空轨迹不编总结**：一个可见动作都没有的样本没有可总结的事。

8. **缺观察的步显式发占位回执，不留悬空 ``tool_calls``。**
   末步失败没取到观察时，也发一条「（本步没有取到页面内容）」的
   tool 消息——一个发出去就没回音的 ``tool_calls`` 是不合法的
   function-calling 序列，训练框架读它会行为未定义。「没采到」与
   「页面真空」的区分靠这句占位文本与 meta 的
   ``missing_observation_count``，不是靠消息缺席（2026-10-15 改，
   原为「少一条就少发一条」）。

9. **死循环步剔出训练视图，重复动作在 meta 里标记**（方案 23 R3-1 /
   R3-2，2026-11-02）。相邻两步「同动作 + 观察逐字相同」时，后一步
   整步不进消息视图——这类步教的是「没反应就再点一次」。**P1/P2
   存档一个字不动**，剔的只是训练视图里的那一步，原始步号记在 meta
   的 ``deduped_steps`` 里可对账。同一 unit 内同一动作出现 ≥2 次时
   （不含被剔的步）逐条记进 ``repeat_actions``；重复不总是死循环
   （滚动加载、换词重搜都可能合法），所以只标不剔。规则与实现见
   :mod:`trajectory_pipeline.assembler.screen`。

10. **候选站点块挂在「搜索之后的那条观察」末尾**（2026-12-07 改）。
    每个访问点首步 ``goto`` 的网址是运行时从**搜索结果页**上抽出来的候选
    （``executor/steps/search.py`` 的 ``extract_candidates``），**不是用户
    给的**——任务只给一句话，网址是搜出来的。旧口径把它挂在首轮 user
    后面（表头「任务提供的候选网址：」），等于把运行时事实伪装成用户
    说的话；现在挂在搜索之后那条观察的末尾：出处与它在页面上的位置一致。
    块里**只列落地页**（``site_outcomes[].landed_url``），没有落地页的
    访问点不列（模板在 :mod:`assembler.task_context`，与 T 共用一份）。
    **首轮 user 回到用户原话**（第 4 条判断不变：空 ``user_prompt``
    仍不发消息）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from trajectory_pipeline import toolcatalog
from trajectory_pipeline.assembler import (
    closing,
    observation_view,
    pool,
    schema,
    screen,
    task_context,
)
from trajectory_pipeline.common.rationale_text import strip_empty_history_lead_in
from trajectory_pipeline.storage import (
    DEFAULT_VIEWS_DIRNAME,
    VIEW_NAMES,
    views_dir as stored_views_dir,
)
from trajectory_pipeline.storage.write_p3 import write_views as storage_write_views


#: 动作错误正文在**投影**里显示的字数上限（H-41）。
#:
#: 全文在 P1 存档里（``steps[i].error`` 原样落盘）⇒ 投影里只放得下一段
#: ⇒ **裁是必须的**。但**裁必须留痕**（本模块 docstring 第 5 条）：
#: 此前只腰斩不留标记 ⇒ 模型看到一段**被腰斩**的错误文本，却没有任何
#: 「这里被截过」的信号——而「动作白做」与「动作失败原因被截断」是
#: 两件不同的事。
#:
#: ⚠️ 与 ``task_view`` 里的同名常量**逐字同款**（O-5：两段投影刻意不互相
#: import，字面一致靠契约测试盯着）。
ACTION_ERROR_CHARS = 120


def views_dir(root: str | Path | None = None) -> Path:
    """``views/`` 目录的绝对路径。**转发到 storage**——存储布局的权威
    在 :func:`trajectory_pipeline.storage.views_dir`，渲染侧不另定义路径
    字面量（改了布局只动 storage 一处）。

    ⚠️ ``parents[1]`` 不是 ``parents[2]`` 的坑及 D8 产物隔离，见 storage
    侧那条 docstring；``tests/unit/test_views.py::Test产物根`` 盯住的是
    ``views.views_dir`` 这个名字能通向正确的目录。
    """
    return stored_views_dir(root)


# ── 观察渲染成文本 ────────────────────────────────────────────────


def render_observation(obs: Mapping[str, Any]) -> str:
    """把一条**训练态观察**渲染成喂给模型的文本。

    :func:`~trajectory_pipeline.assembler.observation_view.render` 的产物
    （P2 里已经是训练态了），这里只做**排版**不再做裁剪。

    空观察渲染成 ``（本步没有取到页面内容）``——**不是**空字符串。
    理由：一条 ``content: ""`` 的 tool 消息在训练时会被当作「页面真的
    什么都没有」，而观察为空有三种成因（没采到 / 被拦 / 真的空），
    它们在 :attr:`Observation.degraded` 里有别，**空字符串会把它们抹平**。

    末尾的 ``[采集降级: …]`` 与 ``[已裁剪: …]`` 是**如实报账**：模型要学会
    看到「这块信息不完整」时说判不了，而不是当成页面上真没有
    （这正是 fail-closed 在训练侧的对应物）。
    """
    if not obs:
        return "（本步没有取到页面内容）"

    # P2 的缺失占位（schema.MISSING_OBSERVATION）：真值为真（否则会被
    # 下游 ``if o`` 真值过滤再次丢掉），但语义就是「没采到」——渲染成
    # 与空观察同一句，不把内部占位结构露给模型。
    if "observation_missing" in (obs.get("degraded") or ()):
        return "（本步没有取到页面内容）"

    parts: list[str] = []
    title = str(obs.get("page_title") or "")
    url = str(obs.get("url") or "")
    if title or url:
        parts.append(f"标题：{title}\n网址：{url}")

    # 读步只排版被读的那一块（方案 23 R4-1）。``read`` 标记既告诉模型
    # 「这不是整页回执」，也告诉读样本的人「其余块没采，不是页面上没有」。
    read = str(obs.get("read") or "")
    if read in ("snapshot", "interactive", "links"):
        label = {
            "snapshot": "正文",
            "interactive": "可交互元素",
            "links": "链接",
        }[read]
        parts.append(f"[读取: {label}]")
        if read == "snapshot":
            body = str(obs.get("body_text") or "")
            parts.append(f"正文：\n{body}" if body else "正文：（空）")
        elif read == "interactive":
            elems = obs.get("interactive_elements") or []
            if elems:
                lines = [observation_view.element_line(e) for e in elems]
                parts.append("可交互元素：\n" + "\n".join(lines))
            else:
                parts.append("可交互元素：（空）")
        else:
            links = obs.get("links") or []
            if links:
                lines = [
                    f"  - {l.get('text', '')} → {l.get('href', '')}".rstrip()
                    for l in links
                ]
                parts.append("链接：\n" + "\n".join(lines))
            else:
                parts.append("链接：（空）")
    else:
        body = str(obs.get("body_text") or "")
        parts.append(f"正文：\n{body}" if body else "正文：（空）")

        elems = obs.get("interactive_elements") or []
        if elems:
            lines = [observation_view.element_line(e) for e in elems]
            parts.append("可交互元素：\n" + "\n".join(lines))
        else:
            parts.append("可交互元素：（空）")

        links = obs.get("links") or []
        if links:
            lines = [
                f"  - {l.get('text', '')} → {l.get('href', '')}".rstrip() for l in links
            ]
            parts.append("链接：\n" + "\n".join(lines))

        counts = f"video 标签 {obs.get('video_tag_count', 0)} 个，iframe {obs.get('iframe_count', 0)} 个"
        parts.append(counts)

    # 「动作白做」与「信息没采到」分列（方案 23 R1-2）：前者是本步动作
    # 报错，后者是 ``degraded``。混成一个标记，模型会把点击失败学成
    # 「页面没内容」。错误正文只放前 120 字，全文在 P1 存档里。
    error = str(obs.get("action_error") or "").strip()
    if error:
        error_cut = len(error) > ACTION_ERROR_CHARS
        if error_cut:
            error = error[:ACTION_ERROR_CHARS - 1] + "…"
        parts.append(f"[本步动作无效: {error}]")
        if error_cut:
            # ⚠️ **裁了就要留痕**（H-41）：此前只腰斩不留标记 ⇒ 模型看到
            # 一段被腰斩的错误文本，**没有任何「这里被截过」的信号**。
            # 与正文同款口径（正文有 ``[内容不完整: …]``，这里有本条）。
            parts.append(
                f"[动作错误已截断: 只显示前 {ACTION_ERROR_CHARS} 字，"
                f"全文见 P1 存档]"
            )

    # 如实报账，不静默省略——见模块 docstring 第 5 条与第 2 条。
    degraded = list(obs.get("degraded") or ())
    if degraded:
        parts.append(f"[采集降级: {'、'.join(str(d) for d in degraded)}]")
    # **精炼留痕**（方案 25）：正文是模型选行裁出来的，不是「页面前 N 字」。
    # 不说破的话，模型会把精简过的正文当成「页面就这么多内容」——
    # 那是在训练侧教出来的幻觉。
    # ⚠️ 与 ``task_view._render_observation_text`` **逐字同款**（O-5：
    # 两段投影刻意不互相 import，字面一致靠契约测试盯着）。
    if obs.get("body_refined"):
        kept_lines = int(obs.get("body_refined_lines") or 0)
        parts.append(f"[内容已精简: 保留 {kept_lines} 行]")
    trunc = obs.get("truncated") or {}
    if trunc.get("source") or trunc.get("view"):
        which = []
        if trunc.get("source"):
            which.append("上游截断")
        if trunc.get("view"):
            which.append("本次裁剪")
        parts.append(f"[内容不完整: {'、'.join(which)}]")
    # ⚠️ **语义模式不出现 `[内容不完整: …]`**（H-41 阶段 2 · 方案 26）：
    # 语义模式下 ``truncated.view`` 恒 false ⇒ 这一支不触发 ⇒「模型挑过的」
    # 与「被规则裁掉的」在文本上**分得开**。回退时 ``truncated.view``
    # 被强制为真 ⇒ 回退的那条**会**出现本标记（诚实记账）。
    return "\n\n".join(parts)


# ── 工具声明 ──────────────────────────────────────────────────────


def _surface_of(sample: Mapping[str, Any]) -> str:
    """这条样本的**工具面**（2026-10-20 方案 15 §7 R1）。

    空串 = 这条 P2 没有工具面身份（2026-10-20 之前建的）→ 按默认面
    渲染。那批样本**真实跑出来的**就是默认面，不是兜底。
    """
    return str(sample.get("tool_surface") or "") or toolcatalog.DEFAULT_SURFACE


def _openai_tool(spec: Mapping[str, Any], surface: str = toolcatalog.DEFAULT_SURFACE) -> dict[str, Any]:
    """一条工具声明 → OpenAI function 定义。

    **参数级的说明与 ``required`` 集合从 :mod:`trajectory_pipeline.toolcatalog`
    取**（唯一真源）。P2 的 ``six.tools[]`` 只存参数**名**列表——那是 P2
    契约的形状；参数语义不在 P2 里，渲染期补齐。

    ⚠️ **这里修掉的是一处实质错位**（2026-10-20）：旧口径下 ``params``
    就是全部入参，于是 ``click`` 的 function 定义长成
    ``properties: {} / required: []``——**模型无从知道要传什么**，
    而真实调用里是两个槽（obscura 面 ``{"tag": ..., "label": ...}``，
    aria 面 ``{"role": ..., "name": ...}``；语义目标在
    ``target`` 里，被 :func:`_arguments` 平铺进 ``arguments``）。
    声明与调用对不上，训出来的模型就会发空参数的点击。
    ``fill`` 同理少两个参数。

    ``type`` 一律 ``"string"``，**不编造类型也不加 enum**——``press`` 的
    ``key`` 本来就是任意按键名，加 enum 会把训练集框死在取值子集上。

    ⚠️ **面是必答项**：``click`` 在 obscura 面是 ``{tag,label}``、在
    aria 面（camoufox / camofox）是 ``{role,name}``。拿错面渲染出来的声明与真实调用对不上，
    而那正是训出「发空参数点击」的那类错。

    ``toolcatalog`` 里查不到这个工具时（catalog 与 P2 漂移）**不抛**——
    抛了会让一条旧 P2 拖垮整批 P3。退化成「只有名字」的声明，
    漂移由 ``tests/contract/test_tool_catalog_contract.py`` 抓。
    """
    name = str(spec.get("name") or "")
    d = toolcatalog.by_name(name, surface)
    if d is None:
        params = list(spec.get("params") or ())
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": str(spec.get("instruction") or ""),
                "parameters": {
                    "type": "object",
                    "properties": {p: {"type": "string"} for p in params},
                    "required": params,
                },
            },
        }
    return toolcatalog.openai_function(d)


def _visible_tools(sample: Mapping[str, Any]) -> list[dict[str, Any]]:
    """模型看得见的工具声明。

    **工具集合由 P2 的 ``six.tools[]`` 决定**（P3 以 P2 为真源——
    交接面是格式不是对象），**可见性由
    :mod:`trajectory_pipeline.toolcatalog` 判**（按 ``visibility`` 字段，
    不按名字黑名单——catalog 新增一个 infrastructure 动作时，
    名字黑名单会漏它进模型可见集）。

    ⚠️ P2 没重建时这里就是旧的（4 个可见工具）——那是**对的**：
    旧 P2 就是旧训练契约，渲染它就该用旧声明。重建整批 P2 后
    （``cli build --overwrite``）这里自动带上新工具。
    两边漂移由 ``tests/contract/test_tool_catalog_contract.py`` 抓。

    **按样本自己的工具面查**（2026-10-20 方案 15 §7 R1）：同名工具在
    两个面里参数不同，面错了就是声明与调用对不上。
    """
    surface = _surface_of(sample)
    out: list[dict[str, Any]] = []
    for spec in sample.get("six", {}).get("tools") or ():
        name = str(spec.get("name") or "")
        d = toolcatalog.by_name(name, surface)
        if d is not None and d.visibility != "model":
            continue
        out.append(_openai_tool(spec, surface))
    return out


def _missing_infra(
    actions: Sequence[Mapping[str, Any]],
    observations: Sequence[Any],
) -> int:
    """``missing_observation_count`` 里有多少来自 **infrastructure 步**。

    判据只有一份（:func:`~trajectory_pipeline.assembler.schema.missing_observation_infra_count`），
    本函数只是转发——T 侧读的是同一个数，两份实现必然漂。
    """
    return schema.missing_observation_infra_count(actions, observations)


# ── messages 视图（通用形态）──────────────────────────────────────


def _candidate_rows(sample: Mapping[str, Any]) -> list[tuple[str, str]]:
    """候选站点的**落地页** ``[(落地页, 标题), …]``——取自 ``site_outcomes``。

    ``site_outcomes[].landed_url`` 是候选被导航后确认的**真实站点地址**
    （``url`` 只是搜索页给的候选链接，百度那种 ``/link?url=<密文>`` 是搜索
    引擎的中转端点，不是站点地址）。``site_title`` 是它在搜索结果里的标题。

    **没有落地页的访问点不列**：导航超时/失败 ⇒ 没有可核验的站点地址 ⇒
    不编。模板与去重口径在 :mod:`assembler.task_context`——P3 与 T 共用
    一份，两段投影不互相 import。
    """
    return [
        (str(s.get("landed_url") or ""), str(s.get("site_title") or ""))
        for s in (sample.get("site_outcomes") or ())
        if isinstance(s, Mapping)
    ]


def _search_last_step(
    steps: Sequence[tuple[int, Mapping[str, Any], Any, Any]],
    sample: Mapping[str, Any],
) -> int | None:
    """搜索单元的**最后一步**的步号——候选站点块挂在它后面。

    判据用现成的 unit 口径（:func:`_unit_of_step`）：落在任何站点区间
    之外的步就是搜索阶段的步。取**最后**一步：多步搜索时，块跟在搜索
    做完的那一步后面，而不是每一步都挂一份。

    返回 ``None`` = 这条轨迹没有搜索步 ⇒ 不挂块。
    """
    last: int | None = None
    for step_index, _act, _obs, _rationale in steps:
        if _unit_of_step(sample, step_index) == "search":
            last = step_index
    return last


def _visible_steps(
    six: Mapping[str, Any],
) -> tuple[list[tuple[int, Mapping[str, Any], Any, Any]], list[Any]]:
    """模型看得见的步：``(step_index, action, observation, rationale)``。

    - **infrastructure 整步跳过**（模块 docstring 第 2 条）：动作连同它
      那一位的观察与思考一起不进消息视图——原地留着只会配到别的
      动作上（那正是 2026-10-15 E005 错位的形态）。
    - **rationale 按 ``step_index`` 查找**（第 6 条）：稀疏序列按列表
      位置取会在中间缺一条时整体串位。
    - 观察缺位时给 ``None``，渲染侧显式发占位回执（第 8 条）。

    多余观察保留在 P2 供审计，消息视图只投影有对应动作的观察。
    """
    actions = list(six.get("actions") or ())
    observations = list(six.get("observations") or [])
    rationales = {
        int(r.get("step_index", -1)): r
        for r in (six.get("rationales") or ())
        if isinstance(r, Mapping)
    }
    steps: list[tuple[int, Mapping[str, Any], Any, Any]] = []
    for i, act in enumerate(actions):
        if act.get("origin") == "infrastructure":
            continue
        obs = observations[i] if i < len(observations) else None
        steps.append((i, act, obs, rationales.get(i)))
    return steps, observations[len(actions) :]


def _unit_of_step(sample: Mapping[str, Any], step_index: int) -> str:
    """这一步属于哪个 unit——**重复判定的边界**。

    ⚠️ **2026-11-03 · re-base 到 per-Run**：per-unit 时代 P2 样本自带
    ``unit`` 键（一条样本 = 一个单元）。per-Run 之后**决策单元不再是样本
    的粒度**，``unit`` 键没了——但**重复判定的边界还在**：跨站点重复
    同一个动作不是死循环（那是「换了一个站再访问」），同站点内才是。

    ⇒ 边界改从 :attr:`Sample.site_outcomes` 的**步区间**取：落在哪个站点
    的区间里就是哪个 ``site-N``；搜索阶段的步算 ``search``。

    老样本（per-unit 时代）自带 ``unit`` 键，直接用它——不拿新口径反推
    老数据。
    """
    unit = str(sample.get("unit") or "")
    if unit:
        return unit
    for s in (sample.get("site_outcomes") or ()):
        if not isinstance(s, Mapping):
            continue
        start = int(s.get("step_start") or 0)
        end = int(s.get("step_end") or 0)
        if start <= step_index < end:
            return f"site-{s.get('index')}"
    return "search"


def _screened_steps(
    sample: Mapping[str, Any],
) -> tuple[
    list[tuple[int, Mapping[str, Any], Any, Any]],
    screen.Screening,
    list[Any],
]:
    """可见步再过一道训练筛选（模块 docstring 第 9 条）。

    返回 ``(保留的可见步, 筛选结果, 多余观察)``。比较对象是**渲染后的
    观察文本**——与模型实际看到的、与审计口径都是同一份（见
    :mod:`assembler.screen`）。
    """
    six = sample.get("six") or {}
    steps, extra = _visible_steps(six)
    rows = [
        screen.Step(
            step_index=i,
            unit=_unit_of_step(sample, i),
            action=act,
            observation=render_observation(obs or {}),
        )
        for i, act, obs, _ in steps
    ]
    screening = screen.screen(rows)
    keep_ids = {s.step_index for s in screening.steps}
    return [t for t in steps if t[0] in keep_ids], screening, extra


def to_messages(sample: Mapping[str, Any]) -> list[dict[str, Any]]:
    """通用 ``{role, content}`` 序列。

    动作与观察交替：``assistant`` 发动作、``user`` 回观察。
    工具调用在这里**降级成纯文本**（``[动作] goto(url=…)``）——
    这份视图的定位是「训练框架不认识 tool_calls 时的保底」，
    要精确的函数调用形态读 ``openai`` 视图。
    """
    six = sample.get("six") or {}
    msgs: list[dict[str, Any]] = []

    system = str(six.get("system_prompt") or "")
    if system:
        msgs.append({"role": "system", "content": system})

    user = str(six.get("user_prompt") or "")
    if user:
        msgs.append({
            "role": "user",
            "content": task_context.first_user_content(user),
        })
    # 空 user_prompt **不发**空消息——见模块 docstring 第 4 条。

    steps, _screening, _extra = _screened_steps(sample)
    cand_block = task_context.candidate_block(_candidate_rows(sample))
    search_last = _search_last_step(steps, sample)
    for step_index, act, obs, rationale in steps:
        msgs.append(
            {
                "role": "assistant",
                "content": _rationale_text(rationale) + _action_line(act),
            }
        )
        # 缺观察也显式发占位回执，不留没有回音的动作——
        # 见模块 docstring 第 8 条。
        text = render_observation(obs or {})
        if cand_block and step_index == search_last:
            # 候选站点块挂在**搜索之后**那条观察的末尾（判断 10）。
            text = f"{text}\n\n{cand_block}"
        msgs.append({"role": "user", "content": text})

    # 任务总结收尾（第 7 条）；空轨迹不编总结。
    closing_text = _closing_text(sample, steps)
    if closing_text is not None:
        msgs.append({"role": "assistant", "content": closing_text})
    return msgs


def _rationale_text(rationale: Any) -> str:
    """一步的思考+结论，渲染成 assistant 消息的**前缀**。

    入参是**按 ``step_index`` 查到的那一条**（可为 ``None``）——
    2026-10-15 起由 :func:`_visible_steps` 按 ``step_index`` 建字典
    查找，不再按列表位置取：``align_rationales`` 的产出是**稀疏**
    序列（中间步没写成就跳号），按位置取会在缺一条时整体串位，
    串位的思考会被时序核查当成幻觉。

    **缺一条不补空串**：``status != "written"`` 时返回空串，
    于是该步的 assistant 消息只有动作——「模型这轮没说话」与
    「压根没生成」在训练文本里同形是**刻意的**：后者用
    ``meta`` 视图的 ``rationale_missing`` 单独可见，
    而在这里编一段占位思考会直接污染 CoT SFT。

    ⚠️ **2026-10-19 增量六十一发现**：本函数历史上读 ``rationale["text"]``
    扁平字段,而生产 P1 实际写的是嵌套 ``rationale["rationale"]["text"]``
    （:func:`trajectory_pipeline.executor.agent_loop._native_think_payload`
    与 thought_refactor 写出形态）。结果是**所有 P1 不论 scripted / agent**
    思考文本都被丢掉,assistant 消息只剩 tool_call。本函数现在先读嵌套、
    后读扁平,两条路径都支持。
    """
    if not isinstance(rationale, Mapping) or rationale.get("status") != "written":
        return ""
    # 嵌套形态：{"rationale": {"text": "...", "conclusion": "..."}}
    inner = rationale.get("rationale")
    if isinstance(inner, Mapping):
        text = str(inner.get("text") or "").strip()
        conclusion = str(inner.get("conclusion") or "").strip()
    else:
        # 扁平形态（兜底）：{"text": "...", "conclusion": "..."} 顶层
        text = str(rationale.get("text") or "").strip()
        conclusion = str(rationale.get("conclusion") or "").strip()
    # 训练侧清洗：去掉「目前没有此前操作。」这类空状态陈述（2026-11-10
    # owner 指出）。P1 原文不动，只清洗组装出来的视图。
    text = strip_empty_history_lead_in(text)
    parts = [p for p in (text, conclusion) if p]
    return ("\n".join(parts) + "\n") if parts else ""


# ── 收尾总结（模块 docstring 第 7 条）──────────────────────────────

#: 分支 → 面向用户的排除原因。字面量的**真源**在
#: :data:`trajectory_pipeline.assembler.closing.CLOSING_DISPOSITION`
#: （P3 与 T 共用）；这里保留同名别名只是为了既有调用方与测试的读法。
#: 与 ``executor.branches.BRANCH_LABELS`` 键集的同步仍由契约测试盯——
#: import executor 会把 P3 的重建焊死在执行端当前版本上
#: （与 ``schema.py`` 不 import executor 同一条纪律）。
_CLOSING_DISPOSITION: dict[str, str] = closing.CLOSING_DISPOSITION


def _closing_text(
    sample: Mapping[str, Any],
    steps: list[tuple[int, Mapping[str, Any], Any, Any]],
) -> str | None:
    """动作流结束后的收尾——**面向用户的答复**（方案 23 R2-1 / R2-2）。

    与 T 共用 :func:`~trajectory_pipeline.assembler.closing.closing_text`：
    同一套模板。⚠️ **2026-11-03 · re-base 到 per-Run**：per-unit 时代
    P3 只带**本单元**的 outcome、T 带整条 run；per-Run 之后**两边的事实
    一样**（整条 run 的站点清单 + 同一个决定性结论）⇒ 两边说的是
    **同一句话**。

    - **空轨迹不编总结**：没有可见的模型动作，就没有可总结的事；
    - **决定性结论**（``sample["outcome"]``，裁定 ②：任务级标签）说成功
      就说找到了，说失败就说没找到——**中途成功过不算成功**；
    - **分支枚举名与分支计数不进文本**——那是并池口径，不是助手语言；
    - 结论来自 :attr:`reflection <Sample.reflection>` 的
      ``rationale.conclusion``——那是模型自己写下的总结，不是本模块编的。

    ⚠️ INC46（2026-10-15）：结论来源从「末步 ``rationale.conclusion``」
    改成 ``reflection``。旧口径下末步 rationale 是**事后反思**，读它的
    conclusion 当收尾恰好对得上；改成**动作前动机**之后，末步 rationale
    写的是「为什么点这一下」——拿它当收尾，整条消息流就会以一句
    「我打算点开看看」结束，而真正的结论没人说。

    没有 reflection 时不补话术——宁可少一句，不拿「预期」冒充「结论」。
    """
    if not steps:
        return None
    provenance = (sample.get("six") or {}).get("provenance") or {}
    delivery = sample.get("delivery_gate") or {}
    if "output_contract" in provenance and delivery.get("status") in {"failed", "not_run"}:
        if provenance.get("task_scope") or (sample.get("outcome") or {}).get("succeeded"):
            return closing.unverified_delivery_text(delivery.get("status"))
    conclusion = ""
    reflection = sample.get("reflection")
    if isinstance(reflection, Mapping):
        rat = reflection.get("rationale")
        if isinstance(rat, Mapping):
            conclusion = str(rat.get("conclusion") or "").strip()

    decisive = sample.get("outcome")
    site_outcomes = [
        (s.get("outcome") if isinstance(s, Mapping) else None)
        for s in (sample.get("site_outcomes") or ())
    ]
    return closing.closing_for_run(
        title=str(sample.get("title") or ""),
        outcomes=closing.run_closing_outcomes(
            decisive=decisive if isinstance(decisive, Mapping) else None,
            site_outcomes=site_outcomes,
        ),
        conclusion=conclusion,
        # 一个站点都没访问到（有动作，但全在搜索阶段）——不说「没找到
        # 可播放网址」，说「没找到可访问站点」：前者是看过了没有，后者
        # 是压根没看。
        no_sites=not site_outcomes,
    )


def _action_line(act: Mapping[str, Any]) -> str:
    """一条动作渲染成一行可读文本。"""
    tool = str(act.get("tool") or "")
    params = dict(act.get("params") or {})
    target = act.get("target")
    if isinstance(target, Mapping):
        params.update({k: v for k, v in target.items() if v})
    if not params:
        return f"[动作] {tool}"
    return f"[动作] {tool}(" + ", ".join(f"{k}={v}" for k, v in params.items()) + ")"


# ── openai 视图（function-calling 形态）───────────────────────────


def to_openai_messages(sample: Mapping[str, Any]) -> list[dict[str, Any]]:
    """OpenAI function-calling 形态。

    ``tool_call_id`` 由 **可见步序号** 派生（``call_0`` / ``call_1``…），
    不取自 P1 的任何字段——P1 里没有可用的调用 id，而 seq 是**确定**的，
    不是猜的（与 :mod:`~trajectory_pipeline.assembler.builder` 用
    ``sample_id`` 反查源存档同款：能从数据算出来的不另找来源）。
    infrastructure 步整步跳过后序号仍**稠密**——消息流里不存在的
    动作不该占号。
    """
    six = sample.get("six") or {}
    msgs: list[dict[str, Any]] = []

    system = str(six.get("system_prompt") or "")
    if system:
        msgs.append({"role": "system", "content": system})
    user = str(six.get("user_prompt") or "")
    if user:
        msgs.append({
            "role": "user",
            "content": task_context.first_user_content(user),
        })

    steps, _screening, _extra = _screened_steps(sample)
    cand_block = task_context.candidate_block(_candidate_rows(sample))
    search_last = _search_last_step(steps, sample)

    for seq, (step_index, act, obs, rationale) in enumerate(steps):
        # 思考段逐步对齐，按 ``step_index`` 查找（模块 docstring 第 6 条）。
        # 少一步就想清一步——只挂第一步等于把后面的思考全丢掉，而模型
        # 要学的恰恰是「上一步看到什么，才决定这一步做什么」。
        text = _rationale_text(rationale).strip() or None
        msgs.append(
            {
                "role": "assistant",
                "content": text,
                "tool_calls": [
                    {
                        "id": f"call_{seq}",
                        "type": "function",
                        "function": {
                            "name": str(act.get("tool") or ""),
                            # 平铺 target（模块 docstring 第 3 条），
                            # 再序列化成 JSON 字符串（方案 23 R3-4）
                            "arguments": _arguments_json(act),
                        },
                    }
                ],
            }
        )
        # 缺观察也显式发占位回执，不留悬空 tool_calls（第 8 条）。
        text = render_observation(obs or {})
        if cand_block and step_index == search_last:
            # 候选站点块挂在**搜索之后**那条观察的末尾（判断 10）。
            text = f"{text}\n\n{cand_block}"
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"call_{seq}",
                "content": text,
            }
        )

    # 任务总结收尾：没有 tool_calls 的 assistant 消息（第 7 条）。
    closing_text = _closing_text(sample, steps)
    if closing_text is not None:
        msgs.append({"role": "assistant", "content": closing_text})
    return msgs


def _arguments(act: Mapping[str, Any]) -> dict[str, Any]:
    """动作 → function-calling 的 ``arguments``（平铺后的 dict）。

    ``params`` 与 ``target`` **平铺合并**。``click`` 没有 params，
    它的语义目标就在 target 里；反过来 ``goto`` 的 url 在 params 里。
    两者键空间不冲突，合并即可。**落盘形态不是这个 dict**，
    见 :func:`_arguments_json`。
    """
    args: dict[str, Any] = dict(act.get("params") or {})
    target = act.get("target")
    if isinstance(target, Mapping):
        for k, v in target.items():
            if v not in (None, ""):
                args[str(k)] = v
    return args


def _arguments_json(act: Mapping[str, Any]) -> str:
    """动作 → 落盘的 ``arguments`` **JSON 字符串**（OpenAI Chat Completions 契约）。

    ``function.arguments`` 在协议里是**字符串**，模型侧发的也是字符串。
    落成 dict 会让按协议解析 ``json.loads`` 的下游崩，或者更糟——静默按
    Python 对象用掉，训出来的模型学会发 dict。改前全量 4902/4902 是 dict
    （2026-11-02 审计，方案 23 R3-4）。``ensure_ascii=False`` 保留中文原样。
    """
    return json.dumps(_arguments(act), ensure_ascii=False)


# ── meta 视图 ─────────────────────────────────────────────────────


def to_meta(sample: Mapping[str, Any]) -> dict[str, Any]:
    """元数据。**训练代码不看它，人工复核与批次筛选看它。**

    四组：

    - **来源**：``sample_id`` / ``task_id`` / ``title`` / ``source_archive``——
      从 id 就能反查 P1，不必开文件。
    - **可用性**：``gate`` / ``rationale_missing`` / ``degraded_from``——
      决定这条能不能进训练集。
    - **结论**：``outcome``（**任务级**，含 ``branch``）——批次级断言的原料；
      ``site_outcomes`` 是**轨迹内的站点级明细**（裁定 ③），
      回答「这条轨迹里到底在哪一步走不通」。
    - **可回放性自查**：``step_count`` / ``observation_count`` /
      ``infrastructure_actions``——见下。

    ⚠️ **2026-10-30 · 方案 23**：``unit`` 键**没了**——一个任务一条轨迹，
    不再按决策单元切分。站点级明细改挂 ``site_outcomes``。
    """
    six = sample.get("six") or {}
    actions = list(six.get("actions") or ())
    observations = list(six.get("observations") or ())
    infra = [
        str(a.get("tool") or "") for a in actions if a.get("origin") == "infrastructure"
    ]
    # 缺失观察占位（schema.MISSING_OBSERVATION）的计数。「没采到」的步
    # 在消息视图里渲染成占位回执（第 8 条），批次筛选时要能数出来——
    # 占位多的样本观察面薄，复核优先级该高。
    missing_obs = sum(
        1
        for o in observations
        if isinstance(o, Mapping) and "observation_missing" in (o.get("degraded") or ())
    )
    steps, screening, extra = _screened_steps(sample)

    # 「模型被告知但这条轨迹没用过」的工具名。
    #
    # ⚠️ 这条信息不显眼时，读样本的人会把**能力声明**当成**已验证的
    # 动作**——看到 tools[] 里有 11 个，就以为这批数据验证过 11 种
    # 能力。而实际只有动作流里出现过的那几个被真实运行验证过。
    # 逐个列出来（不合成计数）：合成之后就分不出「没用到」与「没有」，
    # 而这两者在批次筛选时的处置完全不同。
    #
    # 集合基于 **P2 的 ``six.tools``**（这份样本的声明），不是全局 catalog
    # ——重建前的旧 P2 仍然报旧集合。
    used_tools = {str(a.get("tool") or "") for a in actions}
    visible_tools = [t["function"]["name"] for t in _visible_tools(sample)]
    tools_unused = sorted(set(visible_tools) - used_tools)

    return {
        "sample_id": sample.get("sample_id", ""),
        "task_id": sample.get("task_id", ""),
        "title": sample.get("title", ""),
        "source_archive": sample.get("source_archive", ""),
        "gate": dict(sample.get("gate") or {}),
        "unpaired_observation_count": len(extra),
        "delivery_gate": dict(sample.get("delivery_gate") or {}),
        "rationale_missing": bool(sample.get("rationale_missing", True)),
        # rationale 口径（INC46 分代）：``pre_action`` / ``post_hoc`` / ``""``。
        # **批次筛选必须能看见它**——两代混在一批里，学到的会是
        # 「有时可以未卜先知、有时不行」，而报表上只表现为分数略降。
        "rationale_era": str(sample.get("rationale_era") or ""),
        "degraded_from": list(sample.get("degraded_from") or ()),
        # 任务级结论（裁定 ②：最后一个结论）。
        "outcome": dict(sample["outcome"]) if sample.get("outcome") else None,
        # 站点级明细（裁定 ③）：轨迹内每个访问点的结论。
        # **给人看的**——训练侧只消费上面的 ``outcome``。
        "site_outcomes": list(sample.get("site_outcomes") or ()),
        "provenance": dict(six.get("provenance") or {}),
        # 可回放性：动作与观察必须成对（末步失败允许少一个观察）
        "step_count": len(actions),
        "observation_count": len(observations),
        "missing_observation_count": missing_obs,
        "infrastructure_actions": infra,
        # **其中多少是 infrastructure 步的占位**（P0-1 S3 起）。
        # ``missing_observation_count`` 把「infra 步本来就不带观察」与
        # 「该采却没采到」算成了同一个数；而 infra 步的观察是**可变的**：
        # 2026-11-24 之前 ``new_tab`` 一律没有观察（实测 1363/1363 占位），
        # S3 之后它有新页的观察。⇒ 同一批前后 ``missing_observation_count``
        # 会整体降 1，而那**不是质量变好**。单列这一格，读档的人才能把
        # 两段数字拆开看（与 H-33「批次边界」同族）。
        "missing_observation_infra_count": _missing_infra(actions, observations),
        # 工具面（2026-10-20 方案 15 §7 R1）：这份样本的训练动作空间属于
        # 哪个方言。同名工具在两个面里参数不同（click 是 {tag,label} 还是
        # {role,name}），面错了就是**声明与调用对不上**——训出来的模型会发
        # 空参数的点击。空串 = 旧 P2（没有面身份）→ 按默认面渲染。
        "tool_surface": _surface_of(sample),
        # 能力声明 vs 已验证动作：这条样本没用到的模型可见工具
        "tools_declared": visible_tools,
        "tools_unused": tools_unused,
        # 成对性自查：动作多于观察说明末步没取到观察。消息视图会显式
        # 发占位回执（不留悬空 tool_calls，第 8 条），但批次筛选仍要
        # 能一眼分出「观察齐全」与「有步没采到」。
        "observation_complete": len(observations) >= len(actions),
        # 是否带收尾总结（第 7 条）。空轨迹不编总结——False 即
        # 「这条一个可见模型动作都没有」。
        "closing_summary": _closing_text(sample, steps) is not None,
        # 训练筛选（方案 23 R3-1 / R3-2，2026-11-02）。
        # ``deduped_steps`` 是**原始步号**（与 ``rationale_steps`` 同一
        # 坐标系），逐条列出而不是只给计数——复核时要能指着某一步问
        # 「为什么把它剔了」。``repeat_actions`` 只标留在训练集里的步，
        # 被剔的步由 ``deduped_steps`` 交代。
        "deduped_step_count": len(screening.deduped),
        "deduped_steps": list(screening.deduped),
        "repeat_step_count": len(screening.repeats),
        "repeat_actions": [dict(r) for r in screening.repeats],
        # 思考的覆盖：``rationale_missing`` 只说「一条都没有」，
        # 而「写了 2/3 步」在批次筛选时同样要看得见——**逐条列出来**，
        # 别合成一个计数：合成之后就分不出「缺中间那步」与「缺最后那步」，
        # 而两者的处置不同（前者会让后面的时序核查失去上下文）。
        # ``step_index`` 取条目自带值，不按列表位置——产出是稀疏序列。
        "rationale_steps": [
            {"step_index": int(r.get("step_index", -1)),
             "status": str(r.get("status") or "")}
            for r in (six.get("rationales") or ())
            if isinstance(r, Mapping)
        ],
    }


# ── 汇总 ──────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class ViewResult:
    """一条样本的 P3 渲染结果。"""

    sample_id: str
    written: int = 0
    skipped: tuple[str, ...] = ()
    #: **旧面默认不重渲染**（owner 裁定 2026-11-10）而没落盘的条数。
    #: 单条样本 ⇒ 只可能是 0 或 1；单独计数是为了让调用方能把
    #: 「旧面没渲染」与「已存在／写失败」分开处置。
    legacy_skipped: int = 0


@dataclass(frozen=True, slots=True)
class ViewBuildReport:
    samples: tuple[ViewResult, ...] = ()
    total_written: int = 0
    total_skipped: int = 0
    views_dir: str = ""
    #: 旧面默认不重渲染而没落盘的**总条数**（报表上的独立一行）。
    total_legacy_skipped: int = 0
    #: **交付目录清点结果**（H-33）。``None`` = 没跑清点；
    #: 非 ``None`` 时 ``reason`` 说的是「没清点」的原因。
    #:
    #: ⚠️ P3 是 P2 的渲染 ⇒ 名单 = **P2 目录里的样本 id**；名单之外的视图
    #: 是上一轮（或上一批次）留下的**陈旧产物**——它照样会被训练侧读到
    #: （``storage.read_p3.read_views`` 按 id 直读目录），所以必须清。
    sweep: pool.StaleSweep | None = None

    @property
    def ok(self) -> bool:
        return self.total_skipped == 0


def build_views(
    sample: Mapping[str, Any],
    *,
    root: str | Path | None = None,
    overwrite: bool = False,
    include_legacy: bool = False,
) -> ViewResult:
    """把一条 **P2 JSON** 渲染成三份 P3 并落盘。

    渲染在 :mod:`assembler.views`、**落盘在 :mod:`trajectory_pipeline.storage`
    （:func:`trajectory_pipeline.storage.write_p3.write_views`）**——原子写、
    默认不覆盖、失败进 ``skipped`` 不抛出的语义都在 storage 一侧，这里只
    把渲染好的 payload 交给它。改存储布局不动渲染，反之亦然。

    ⚠️ **旧面默认不重渲染**（owner 裁定 2026-11-10）：旧面样本的视图落
    legacy 池是**按需**的（``include_legacy=True``），默认跳掉并记进
    ``legacy_skipped``——否则清过的池会自己长回来。
    """
    sid = str(sample.get("sample_id") or "")
    if not sid:
        return ViewResult(sample_id="", written=0, skipped=("<no-sample_id>",))

    # 分池（方案 23 R3-3）：交付面落 ``views/``，旧面落
    # ``legacy/<surface>/views/``。面认不出就**不落**——猜一个面等于让
    # 三份视图去错池，而错池不会报错，只会在训练方那里变成两代格式混排。
    surface = str(sample.get("tool_surface") or "")
    if surface not in pool.KNOWN_SURFACES:
        return ViewResult(
            sample_id=sid,
            written=0,
            skipped=(f"{sid} (<no-tool_surface: {surface!r}>)",),
        )
    # 旧面默认**不重渲染**（owner 裁定 2026-11-10）：旧面是只读存量，
    # 不自己长回来。要重建旧批次显式传 ``include_legacy=True``。
    if not pool.should_render(surface, include_legacy=include_legacy):
        return ViewResult(
            sample_id=sid,
            written=0,
            skipped=(f"{sid} (旧面 {surface}：{pool.LEGACY_SKIP_REASON})",),
            legacy_skipped=1,
        )
    target_root = pool.pool_root(views_dir(root).parent, surface)

    payloads = {
        "messages": to_messages(sample),
        "openai": {
            "sample_id": sid,
            "messages": to_openai_messages(sample),
            "tools": _visible_tools(sample),
        },
        "meta": to_meta(sample),
    }
    rep = storage_write_views(payloads, sid, root=target_root, overwrite=overwrite)
    return ViewResult(sample_id=rep.sample_id, written=rep.written, skipped=rep.skipped)


def build_views_from_dir(
    samples_root: str | Path | None = None,
    *,
    root: str | Path | None = None,
    overwrite: bool = False,
    include_legacy: bool = False,
    prune_stale: bool = False,
) -> ViewBuildReport:
    """读一整个 P2 目录，逐条渲染 P3。

    **坏样本不打断整批**——同 :func:`trajectory_pipeline.assembler.builder.build_all`：
    一条样本序列化失败只进 ``skipped``，其余继续。

    Args:
        prune_stale: **按本轮名单清点交付目录**（H-33）：``views/`` 里
            **不在 P2 目录名单内**的视图移进 ``quarantine/views/``。
            ⚠️ 名单取的是 **P2 目录**而不是「本轮渲染出来的」——
            P3 是 P2 的渲染，两边必须一一对应；默认不覆盖时已存在的
            视图是「跳过」不是「没产出」，拿「渲染出来的」当名单会误伤。
    """
    base = (
        Path(samples_root)
        if samples_root is not None
        else views_dir(root).parent / "samples"
    )
    # 分池（方案 23 R3-3）：先把**已存在**的旧面视图成组挪出交付目录。
    # 只认 ``*_meta.json`` 为组主文件（三份里只有它带 ``tool_surface``）。
    migration = pool.migrate_views(views_dir(root))

    results: list[ViewResult] = []
    total_written = 0
    total_skipped = 0
    total_legacy_skipped = 0
    for path in sorted(base.glob("*.json")):
        try:
            sample = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            results.append(
                ViewResult(
                    sample_id=path.stem, written=0, skipped=(f"{path.name} ({exc})",)
                )
            )
            total_skipped += 1
            continue
        res = build_views(
            sample, root=root, overwrite=overwrite,
            include_legacy=include_legacy,
        )
        results.append(res)
        total_written += res.written
        total_skipped += len(res.skipped)
        total_legacy_skipped += res.legacy_skipped
    # ── 按本轮名单清点交付目录（H-33）────────────────────────────────
    sweep: pool.StaleSweep | None = None
    if prune_stale:
        sweep = _sweep_views_against_samples(base, root, migration.unclassified)

    pool.record_pool(
        views_dir(root),
        moved=migration.moved,
        unclassified=migration.unclassified,
        primary_glob="*_meta.json",
        legacy_skipped=total_legacy_skipped,
        quarantined=sweep.moved if sweep is not None else (),
    )
    return ViewBuildReport(
        tuple(results), total_written, total_skipped, str(views_dir(root)),
        total_legacy_skipped, sweep,
    )


def _sweep_views_against_samples(
    samples_base: Path,
    root: str | Path | None,
    unclassified: Sequence[str] = (),
) -> pool.StaleSweep:
    """按 **P2 目录现有的 id** 清点 P3 交付目录（H-33）。

    ⚠️ **只在读侧就是交付目录时清点**：读别的目录算出的名单与交付目录
    无关 ⇒ 清点会把**别的批次**的视图搬走（源目录指错时就是这样）。
    不清点 + 说清原因，比清错好。

    ⚠️ **P2 目录不存在 ⇒ 不清点**：那是**路径指错了**，不是「P2 是空的」。
    两者必须分得开——把整目录搬开来「回应」一个不存在的目录 = 毁数据。

    ⚠️ **P2 目录存在但为空 ⇒ 清点（清空）**：P3 是 P2 的镜像，
    P2 空了 P3 就该跟着空。否则「P2 全被剔掉」这一轮会留下**整整一批**
    P3 陈旧视图——而它们**照样进 SFT 语料**（``read_views`` 按 id 直读目录）。
    """
    delivery_samples = views_dir(root).parent / "samples"
    if not samples_base.is_dir():
        return pool.StaleSweep(
            kind="views",
            reason=f"读侧 P2 目录不存在（{samples_base}）⇒ 路径指错，不清点",
        )
    if Path(samples_base).resolve() != delivery_samples.resolve():
        return pool.StaleSweep(
            kind="views",
            reason="读侧 P2 目录不是交付目录 ⇒ 名单与交付目录不同源，不清点",
        )
    roster = {p.stem for p in samples_base.glob("*.json") if p.is_file()}
    return pool.quarantine_offroster_views(
        views_dir(root), roster=roster, skip_names=unclassified,
    )


__all__ = [
    "VIEW_NAMES",
    "DEFAULT_VIEWS_DIRNAME",
    "views_dir",
    "render_observation",
    "ViewResult",
    "ViewBuildReport",
    "to_messages",
    "to_openai_messages",
    "to_meta",
    "build_views",
    "build_views_from_dir",
]
