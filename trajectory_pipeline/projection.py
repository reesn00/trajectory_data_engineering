"""训练侧两段投影的**一致性口径**——跨层地基，不属 ``assembler``。

为什么放在顶层
--------------
同一份轨迹要发两段：

* ``messages``——纯文本形态（``[动作] goto(…)``），留给 LS 给人看；
* ``openai.messages``——function-calling 形态，训练侧喂模型。

O-5 / 方案 23 R5-2 要求两段**逐条一致**：同一动作序列 / 同一观察内容 /
同一收尾，差异只允许形态。这条校验要被两个地方调用：

- :mod:`trajectory_pipeline.assembler.task_view` —— 渲染完、**落盘前**；
- :mod:`trajectory_pipeline.evaluation.ls_bridge.exporter` —— **导出前**，
  拦旧批次 / 人手改过的 T 视图。

而 ``ls_bridge`` 是 evaluation 层，契约测试
（``test_ls_bridge_d145_contract.py::TestImportBoundary``）**禁止它
import assembler**；T 也不该反向依赖 evaluation。两边都挂不了，于是同
:mod:`trajectory_pipeline.toolcatalog` 的处理：放到顶层，只放字面量与
纯函数，**不 import 任何功能模块**。

除了「两段都发」的验收，这个模块还兜住一个更隐蔽的失效：渲染器一旦
分叉，LS 上标注员看到的与训练侧喂进去的是两个故事，而报表上看不出
异常——两边都「成功导出」。
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

#: messages 侧动作行的前缀。渲染器（``views._render_action`` /
#: ``task_view._render_action``）按它写，本模块按它读——改前缀就是改
#: 两段的对齐口径。
ACTION_PREFIX = "[动作] "
SEARCH_VIEW = "task-view.v4"
LEGACY_BROWSER_DISCOVERY = "session-camofox.v1"
BROWSER_DISCOVERY_VERSION = "session-camofox.v2"


def retrieval_plain(messages: list[dict]) -> list[dict]:
    """Render the same retrieval actions and receipts as plain conversation turns."""
    result = []
    for m in messages:
        if m.get("tool_calls"):
            fn = m["tool_calls"][0]["function"]
            action = f"{ACTION_PREFIX}{fn['name']}({fn['arguments']})"
            content = m.get("content")
            result.append({"role": "assistant", "content": f"{content}\n{action}" if content else action})
        elif m["role"] == "tool":
            result.append({"role": "user", "content": m["content"]})
        else:
            result.append(m)
    return result


def search_projection_digest(session: dict, provenance: dict) -> str:
    """Bind a standalone replay to its exchange, source references and restoration data."""
    data = [session["session_id"], session["status"], session["messages"], session["tools"],
            session["inputs"], {k: v for k, v in provenance.items() if k != "digest"}]
    return hashlib.sha256(json.dumps(data, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def restore_search_session(session: dict, provenance: dict) -> dict:
    """Recover original Hermes inputs from one task-view.v4 session."""
    if search_projection_digest(session, provenance) != provenance["digest"]:
        raise ValueError("Search projection changed")
    if "original_system" in provenance:
        session = dict(session, messages=[provenance["original_system"], *session["messages"][1:]])
    if suffix := provenance.get("system_suffix"):
        system, *tail = session["messages"]
        if system["role"] != "system" or not system["content"].endswith(suffix):
            raise ValueError("Synthesis environment changed")
        original = dict(system, content=system["content"].removesuffix(suffix))
        session = dict(session, messages=[original, *tail])
    calls = provenance["calls"]
    names = {c["name"] for c in calls.values()}
    tools = [t for t in session["tools"] if t["function"]["name"] not in names]
    if "removed_tool" in provenance:
        tools.insert(*provenance["removed_tool"])
    if not calls:
        return dict(session, tools=tools)
    start = provenance["message_index"]
    end = start + 2 * len(calls)
    messages = session["messages"]
    discovery = provenance.get("browser_discovery_version")
    if discovery == LEGACY_BROWSER_DISCOVERY:
        # 旧版额外复制了两次用户提问和两次助手答复，只有中间的调用与回执参与配对校验。
        reference = messages[start:start + 8]
        if ([m["role"] for m in reference] != ["user", "assistant", "tool", "assistant"] * 2
                or any(m.get("tool_calls") for m in reference[::4] + reference[3::4])):
            raise ValueError("Invalid browser discovery reference")
        end += 4
        replay = reference[1:3] + reference[5:7] + messages[start + 8:end]
    else:
        replay = messages[start:end]
    if discovery is not None:
        prefix = [c["function"]["name"] for m in replay[:6] for c in m.get("tool_calls") or []]
        if (discovery not in (LEGACY_BROWSER_DISCOVERY, BROWSER_DISCOVERY_VERSION)
                or prefix != ["tool_search", "tool_describe", "search"]
                or (discovery == BROWSER_DISCOVERY_VERSION
                    and any(not (m.get("content") or "").strip() for m in replay[:4:2]))):
            raise ValueError("Invalid browser discovery reference")
    ids = set()
    for action, reply in zip(replay[::2], replay[1::2], strict=True):
        call, = action["tool_calls"]
        cid = call["id"]
        if (not cid or cid in ids or calls[cid]["name"] != call["function"]["name"]
                or action["role"] != "assistant" or reply["role"] != "tool"
                or reply["tool_call_id"] != cid):
            raise ValueError("Unpaired search projection")
        ids.add(cid)
    if (ids != set(calls) or tool_declaration_problems(session["tools"], replay)
            or any(c["id"] in ids for m in messages[:start] + messages[end:]
                   for c in m.get("tool_calls") or [])):
        raise ValueError("Invalid search projection")
    original = provenance["original_messages"]
    if (original[0]["tool_calls"][0]["id"] != provenance["original_call_id"]
            or original[0]["tool_calls"][0]["function"]["name"] != "get_search_results"):
        raise ValueError("Invalid search replacement")
    receipt = json.loads(replay[-1]["content"])
    delivered = json.loads(original[1]["content"])
    if "filter_candidates" in names:
        receipt.pop("counts")
    elif "search" in names:
        receipt = {key: receipt[key] for key in delivered}
    if receipt != delivered:
        raise ValueError("Projected delivery differs from Hermes receipt")
    return dict(session, tools=tools, messages=messages[:start] + original + messages[end:])


def _plain_think(content: str) -> str:
    """messages 侧 assistant content → 思考段（动作行之前的部分）。"""
    return content.split(ACTION_PREFIX, 1)[0].strip()


def _plain_action_name(content: str) -> str:
    """messages 侧 assistant content → 动作行的工具名。"""
    index = content.find(ACTION_PREFIX)
    if index < 0:
        return ""
    rest = content[index + len(ACTION_PREFIX):].strip()
    return rest.split("(", 1)[0].strip()


def message_digest(messages: list[dict]) -> str:
    """Bind the OpenAI fields used for supervision to the actual request prefix."""
    normalized = []
    for m in messages:
        # Hermes 在下一轮请求中重排参数键并压缩空格。只在摘要中规范化，原始调用不改写。
        calls = [[c["id"], c["function"]["name"], json.loads(c["function"]["arguments"])]
                 for c in m.get("tool_calls") or []]
        normalized.append([m["role"], m.get("content") or "", m.get("tool_call_id"), calls])
    return hashlib.sha256(json.dumps(normalized, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def session_steps(messages: list, tools: list, inputs: list, *, blocked: set | None = None) -> list[tuple]:
    """Verify the model-visible prefix and offered tools at every request."""
    declared = {t["function"]["name"] for t in tools}
    if (len(messages) < 3 or messages[0]["role"] != "system"
            or messages[1]["role"] != "user" or not messages[1]["content"]
            or messages[-1]["role"] != "assistant" or messages[-1].get("tool_calls")
            or len(declared) != len(tools) or tool_declaration_problems(tools, [])):
        raise ValueError("Invalid retrieval conversation")
    steps = []
    seen = set()
    # Hermes 构造下一轮时会剥去工具调用前说明文字的首尾空白。只在核对请求时重现该处理。
    stripped = [dict(m, content=(m.get("content") or "").strip())
                if m.get("role") == "assistant" and m.get("tool_calls") else m for m in messages]
    for i, req in zip(range(2, len(messages), 2), inputs, strict=True):
        if req["length"] != i or (req["digest"] != message_digest(messages[:i])
                                  and req["digest"] != message_digest(stripped[:i])):
            raise ValueError("Model input differs from archived messages")
        if i == len(messages) - 1:
            break
        action, reply = messages[i:i+2]
        call, = action["tool_calls"]
        fn = call["function"]
        denied = bool(blocked and call["id"] in blocked and (
            fn["name"] not in req["tools"] or tool_declaration_problems(tools, [action])))
        if (not call["id"] or call["id"] in seen or action["role"] != "assistant"
                or reply["role"] != "tool" or reply["tool_call_id"] != call["id"]
                or not set(req["tools"]) <= declared or (not denied and (
                    fn["name"] not in req["tools"] or tool_declaration_problems(tools, [action])))):
            raise ValueError("Unpaired or unavailable retrieval action")
        seen.add(call["id"])
        receipt = {"error": reply["content"]} if denied else json.loads(reply["content"])
        steps.append((call["id"], fn["name"], json.loads(fn["arguments"]), receipt))
    if len(inputs) != len(steps) + 1:
        raise ValueError("Missing final request")
    return steps


def projection_problems(
    messages: Sequence[Mapping[str, Any]],
    openai_messages: Sequence[Mapping[str, Any]],
    *, native_ids: bool = False,
) -> list[str]:
    """逐条比对两段投影，返回不一致项（空列表 = 对齐）。

    比较项（对应方案 23 §5 A14）：

    - 动作数 / 工具名序列 / ``tool_call_id`` 是否按顺序稠密；
    - 每步思考文本（messages 的动作行前缀 vs openai 的 ``content``）；
    - 每步观察文本（messages 的 ``role=user`` vs openai 的 ``role=tool``）；
    - 收尾文本（两段末条无动作的 assistant）。
    """
    problems: list[str] = []
    plain_raw = list(messages or ())
    fc_raw = list(openai_messages or ())
    # 坏档里可能是标量 / 数组元素——不崩，按「这侧少了一条」报出来。
    # 导出侧对旧档 / 手改档跑这个函数，崩溃会把整批导出打断。
    plain = [m for m in plain_raw if isinstance(m, Mapping)]
    fc = [m for m in fc_raw if isinstance(m, Mapping)]
    if len(plain) != len(plain_raw):
        problems.append("messages 里有非对象元素")
    if len(fc) != len(fc_raw):
        problems.append("openai.messages 里有非对象元素")

    plain_actions = [
        i for i, m in enumerate(plain)
        if m.get("role") == "assistant"
        and ACTION_PREFIX in str(m.get("content") or "")
    ]
    fc_actions = [i for i, m in enumerate(fc) if m.get("tool_calls")]
    paired = {i + 1 for i in fc_actions}
    for i, message in enumerate(fc):
        if message.get("role") == "tool" and i not in paired:
            problems.append(f"第 {i} 条消息的 tool_call_id 没有对应调用")
    if len(plain_actions) != len(fc_actions):
        problems.append(
            f"动作数不一致：messages={len(plain_actions)} openai={len(fc_actions)}"
        )

    ids = set()
    for seq, (pi, fi) in enumerate(zip(plain_actions, fc_actions)):
        pa = plain[pi]
        fa = fc[fi]
        pcontent = str(pa.get("content") or "")
        fcontent = str(fa.get("content") or "").strip()
        if _plain_think(pcontent) != fcontent:
            problems.append(f"第 {seq} 步思考文本不一致")

        pname = _plain_action_name(pcontent)
        calls = fa.get("tool_calls") or []
        # 一个动作步对应恰好一条 tool_call（契约）——多条时下面按第 0 条比
        # 名字会掩盖「一条平文本动作被拆成两条调用」。
        if len(calls) != 1:
            problems.append(f"第 {seq} 步 tool_calls 不是恰好一条：{len(calls)}")
        fname = str((calls[0].get("function") or {}).get("name") or "") if calls else ""
        if pname != fname:
            problems.append(f"第 {seq} 步工具名不一致：{pname!r} vs {fname!r}")
        expected = f"call_{seq}"
        if native_ids and len(calls) == 1:
            expected = calls[0].get("id")
            if not isinstance(expected, str) or not expected.strip() or expected in ids:
                problems.append(f"第 {seq} 步原始 tool_call_id 为空或重复")
            else:
                ids.add(expected)
        elif len(calls) == 1 and calls[0].get("id") != expected:
            problems.append(
                f"第 {seq} 步 tool_call_id 不是 call_{seq}：{calls[0].get('id')!r}"
            )

        pobs = (
            plain[pi + 1]
            if pi + 1 < len(plain) and plain[pi + 1].get("role") == "user"
            else None
        )
        fobs = (
            fc[fi + 1]
            if fi + 1 < len(fc) and fc[fi + 1].get("role") == "tool"
            else None
        )
        if (pobs is None) != (fobs is None):
            problems.append(f"第 {seq} 步观察一侧缺失")
        elif pobs is None:
            problems.append(f"第 {seq} 步缺少观察")
        else:
            if str(pobs.get("content") or "") != str(fobs.get("content") or ""):
                problems.append(f"第 {seq} 步观察文本不一致")
            if fobs.get("tool_call_id") != expected:
                problems.append(
                    f"第 {seq} 步观察的 tool_call_id 不是 {expected}"
                )

    def _closing_of(items, *, action_key):
        close = None
        for m in items:
            if m.get("role") != "assistant":
                continue
            if action_key(m):
                continue
            close = str(m.get("content") or "")
        return close

    pclose = _closing_of(
        plain, action_key=lambda m: ACTION_PREFIX in str(m.get("content") or "")
    )
    fclose = _closing_of(fc, action_key=lambda m: bool(m.get("tool_calls")))
    if pclose != fclose:
        problems.append("收尾文本不一致")

    return problems


def tool_declaration_problems(
    tools: Sequence[Mapping[str, Any]],
    openai_messages: Sequence[Mapping[str, Any]],
) -> list[str]:
    """校验 ``tools`` 声明与 messages 里的真实调用是**同一个工具面**。

    为什么单独一条（Q-A1）
    ----------------------
    :func:`projection_problems` 只比两段 messages 的动作名 / 观察 / 收尾。
    工具名在两个面里**同名不同参**（``click`` 在 obscura 面是
    ``{tag,label}``、在 camofox 面是 ``{role,name}``），所以「声明取错面」
    时两段 messages 仍然逐字对齐，报表上看不出异常；只有把**声明**和
    **调用参数**放在一起比才露馅。

    只查两件事：

    1. 调用的工具名必须在 ``tools`` 里声明；
    2. ``arguments`` 的键必须 ⊆ 该工具声明的 ``parameters.properties``。

    **不校验 required**：模型漏填参数是另一类问题（训练样本里可能真实
    存在），拿它当落盘闸门会误伤正常样本；而「参数键根本不在声明里」
    已经足以抓住面错配。
    """
    problems: list[str] = []
    declarations: dict[str, set[str]] = {}
    for tool in tools or ():
        if not isinstance(tool, Mapping):
            problems.append("tools 里有非对象声明")
            continue
        function = tool.get("function")
        if not isinstance(function, Mapping):
            problems.append("tools 里有缺少 function 的声明")
            continue
        name = str(function.get("name") or "")
        if not name:
            problems.append("tools 里有空名字的声明")
            continue
        parameters = function.get("parameters")
        properties = (
            parameters.get("properties")
            if isinstance(parameters, Mapping)
            else None
        )
        keys = set(properties) if isinstance(properties, Mapping) else set()
        if name in declarations:
            problems.append(f"工具 {name!r} 被声明了多次（工具面有歧义）")
            continue
        declarations[name] = keys

    for i, message in enumerate(openai_messages or ()):
        if not isinstance(message, Mapping):
            continue
        calls = message.get("tool_calls")
        if calls is None:
            continue
        if not isinstance(calls, Sequence) or isinstance(calls, (str, bytes)):
            problems.append(f"第 {i} 条消息的 tool_calls 不是数组")
            continue
        for j, call in enumerate(calls):
            if not isinstance(call, Mapping):
                problems.append(f"第 {i} 条消息第 {j} 个 tool_call 不是对象")
                continue
            function = call.get("function")
            if not isinstance(function, Mapping):
                problems.append(f"第 {i} 条消息第 {j} 个 tool_call 缺 function")
                continue
            name = str(function.get("name") or "")
            if name not in declarations:
                problems.append(
                    f"第 {i} 条消息调用了未声明的工具 {name!r}"
                    "（声明与真实调用不是同一个工具面）"
                )
                continue
            raw = function.get("arguments")
            if isinstance(raw, Mapping):
                args: Any = dict(raw)
            else:
                try:
                    args = json.loads(raw or "{}")
                except (TypeError, ValueError):
                    problems.append(
                        f"第 {i} 条消息工具 {name!r} 的 arguments 不是合法 JSON"
                    )
                    continue
            if not isinstance(args, Mapping):
                problems.append(
                    f"第 {i} 条消息工具 {name!r} 的 arguments 不是 JSON 对象"
                )
                continue
            extra = set(args) - declarations[name]
            if extra:
                problems.append(
                    f"第 {i} 条消息工具 {name!r} 的参数 {sorted(extra)} "
                    "不在声明里（疑似工具面错配）"
                )
    return problems


__all__ = [
    "ACTION_PREFIX",
    "BROWSER_DISCOVERY_VERSION",
    "LEGACY_BROWSER_DISCOVERY",
    "SEARCH_VIEW",
    "retrieval_plain",
    "restore_search_session",
    "search_projection_digest",
    "projection_problems",
    "tool_declaration_problems",
]
