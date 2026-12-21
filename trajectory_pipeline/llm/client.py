"""OpenAI 兼容 chat-completions 客户端——全树唯一的 LLM 出口。

**凭据从环境变量读，绝不进代码/测试/文档/日志。** 本模块的
:func:`LLMConfig.__repr__` 刻意不吐 key，异常消息也只带 base_url 与
model：异常会被打进日志和终端，那是凭据最容易泄漏的地方。

为什么单开一层而不是各处直接 httpx：已实测本项目后端**不强制
``json_schema``**，模型会漂字段名、套 ``<think>``、首轮跑偏。解析、
重试、fail-soft 必须是共享资产——写在 :mod:`~trajectory_pipeline.llm.schema_parse`
里，各模块只管调 :meth:`LLMClient.complete` 再把文本交给它。

四条纪律：

1. **失败不是异常，是返回值。** :meth:`complete` 返回 ``None`` 而非抛异常。
   调用方（感知层）的契约是 I4 fail-closed，它需要「判不出来」这个信号；
   让异常穿透会把「后端挂了」变成「整个批次崩了」。
2. **不重试到改变结论。** 重试只针对**传输层失败**（连不上/超时/5xx）；
   解析失败不重试——模型稳定地返回同一种坏格式，重试只是烧时间。
3. **超时是必填，不是默认值。** 本机推理可能跑几十秒，而 executor 的
   单站超时是 40s 量级；LLM 超时必须短于它，否则感知层先超时、
   判定根本没回来。
4. **懒加载 httpx。** 缺 httpx 时本模块仍可 import（``from_env`` 与
   :class:`LLMConfig` 都能用），只有真要发请求才报错。
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

#: 环境变量名前缀。带 ``TRAJECTORY_`` 前缀是为了**不与存量 v1 的
#: ``LLM_*`` 撞名**——两棵树在同一台机器上跑，共用变量名会让一次
#: 调参同时改动两边，而 v1 是冻结的，改了不该生效却生效了。
ENV_BASE_URL = "TRAJECTORY_LLM_BASE_URL"
ENV_MODEL = "TRAJECTORY_LLM_MODEL"
ENV_API_KEY = "TRAJECTORY_LLM_API_KEY"
ENV_TIMEOUT_S = "TRAJECTORY_LLM_TIMEOUT_S"
ENV_MAX_TOKENS = "TRAJECTORY_LLM_MAX_TOKENS"
#: 流式开关：``off``（默认）/ ``auto``（探测后决定）/ ``on``（强制）。
#: 见 :data:`DEFAULT_STREAM`。
ENV_STREAM = "TRAJECTORY_LLM_STREAM"
#: 流式的**段间空闲**预算。见 :data:`DEFAULT_IDLE_TIMEOUT_S`。
ENV_IDLE_TIMEOUT_S = "TRAJECTORY_LLM_IDLE_TIMEOUT_S"
#: **熔断阈值**（H-31）。连续这么多次不可重试的 4xx ⇒ 判定「本批 LLM
#: 不可用」⇒ 该批判分不可信、不许并池。
ENV_CIRCUIT_THRESHOLD = "TRAJECTORY_LLM_CIRCUIT_THRESHOLD"

#: 升配后端（方案 13 §3.5 G2）。EscalateModel 处置触发时 agent 循环从主
#: 后端切到这一个——**全部可选**：一个都没配 = 无升配能力（处置降级为
#: 只落事件不切后端，不 fail）；只配了一半（有 BASE_URL 没 MODEL 或反之）
#: = 配置错误，**报错不猜**——与主后端同一条「缺件即报错」纪律：猜一个
#: 默认模型的后果是升配悄悄失效，而报表上只会看到「这批 unresolved 多」，
#: 没人会想到去查升配压根没接上。
#:
#: 刻意**不复用主后端的三键**：主后端与升配后端是两台机器两份模型
#: （典型形态：主 = 本地小模型省钱，升配 = 远端大模型救场），共用键名
#: 就意味着升配只能升向「同一台机器的另一个模型」，那不是能力限制，
#: 是键名偷换了设计。
ENV_ESCALATE_BASE_URL = "TRAJECTORY_LLM_ESCALATE_BASE_URL"
ENV_ESCALATE_MODEL = "TRAJECTORY_LLM_ESCALATE_MODEL"
ENV_ESCALATE_API_KEY = "TRAJECTORY_LLM_ESCALATE_API_KEY"

#: 默认超时。**跑批校准值，30 → 90 → 600**（2026-10-11 / 2026-11-17 H-41）：
#:
#: 30s 对判断点 ① 不够——① 的请求送进模型的是整个搜索结果链接窗口
#: （实测 5 条里超时 3 条，见 docs/04-运行手册.md），而 ① 发生在
#: **搜索阶段**、不受 ``RunConfig.per_site_timeout_s`` 的单站遍历约束，
#: 给 90s 不会拖垮整批。
#:
#: ⚠️ **2026-11-17（H-41 · 阶段 1）：90 → 600，与输出预算同 commit**。
#: 理由是**输入也变大了**：200k 输入 + 128k 输出 ⇒ 延迟必然远超 90 秒。
#: 只抬预算不抬超时的后果是 **100% 的精炼请求超时**，而且
#: **静默完整保留原文**——超时走 ``transport:``、**不走**
#: ``budget:`` ⇒ 精炼层那条「换大预算重试」根本不触发 ⇒ 整条作废，
#: 报表上只多一行「失败」，看不出「预算变了」这个真正的原因。
#:
#: ⚠️ **300~600s 之间取 600** 的代价要说清楚：
#:
#: - **非流式**（默认）：一次超时的成本是 ``max_retries + 1`` 次尝试 ×
#:   600s = **1800s（30 分钟）**。精炼层对 ``transport:`` 还会再重试
#:   一整轮 ⇒ 一个分段最坏 ≈ 60 分钟。
#: - **流式**（``TRAJECTORY_LLM_STREAM=on|auto``）：卡死不再等满 600s——
#:   段间空闲超 ``DEFAULT_IDLE_TIMEOUT_S``（300s）就断
#:   （``transport:idle_timeout``）⇒ 最坏 ≈ 3 × 300s = **15 分钟**
#:   （精炼层再翻一倍 ≈ 30 分钟）。
#:   ⚠️ 但**生成得慢**的请求仍由本值收口：一个每秒吐一个 token 的请求
#:   不会靠空闲超时自动放过 ⇒ 流式把「卡死」与「慢」分开了，两者的
#:   处置却仍然是两个时限各管一头（空闲管卡死，总墙钟管慢）。
#:
#: 要压非流式的上界只有两条路：把 ``max_retries`` 调小，或把
#: ``timeout_s`` 用环境变量 ``TRAJECTORY_LLM_TIMEOUT_S`` 调小——
#: **别写死在代码里**。
#:
#: ⚠️ **与 ``per_site_timeout_s`` 的关系**：那个是 ``asyncio.wait_for``
#: 的**站点遍历**预算，而本客户端是**同步**的 ⇒ 同步调用期间事件循环
#: 被占住 ⇒ ``wait_for`` 的超时回调**跑不到** ⇒ 它拦不住 LLM 调用。
#: ⇒ **真正兜底的是这里的 ``timeout_s``**，不是 ``per_site_timeout_s``。
#:
#: 环境变量 ``TRAJECTORY_LLM_TIMEOUT_S`` 仍可覆盖此默认值。
DEFAULT_TIMEOUT_S = 600.0

#: **流式的段间空闲预算**（秒）：一次请求最多等这么久没有新字节。
#:
#: 三个时钟的分工（流式下）：
#:
#: - connect ≈ 10s：连不上；
#: - 本值：排队 / 预填充太久，或生成中途静默；
#: - :data:`DEFAULT_TIMEOUT_S`：**总墙钟**（逐行检查 ``perf_counter``）。
#:
#: ⚠️ **总时限拦不住一个正在阻塞的 read** ⇒ 最坏越界 = 一个空闲周期
#: （600 + 300s 量级）。不要把它说成硬顶。
#:
#: ⚠️ **它必须 ≥ 健康调用的首字时间**，否则会把「慢」当成「卡」：
#: 一次超时会被重试（重试又是一次完整生成）⇒ 又慢又贵，还把好数据
#: 打成失败。实测（2026-12-03，E029 旁挂 57 次调用，非流式口径）：**单次
#: 调用 p50 71.5s、p90 147.7s、最长 620.9s**（后端比历史基线慢约 5 倍）。
#: ⇒ 取 **300s**：覆盖 p90 还留一倍余量，而真卡死（600s 一个字节没有）
#: 会在 300s 被切断，而不是等满 600s。
#:
#: ⚠️ 实测（2026-12-03，同一台后端走流式）：**首字 p50 1.1s、段间间隔
#: p50 1.2s / 最长 9.6s** ⇒ 300s 比健康值宽了两个数量级。**流式与
#: 非流式的总耗时不可直接比**（非流式那 620.9s 里混着一次 600s 超时
#: 重发），要判「后端变慢」得看同一口径的两批。
#:
#: ⚠️ 这个数**跟着后端走**：换机器/换模型要重测（症状：``idle_timeout``
#: 频繁出现在失败原因分布里）。用 ``TRAJECTORY_LLM_IDLE_TIMEOUT_S`` 调。
DEFAULT_IDLE_TIMEOUT_S = 300.0

#: **流式默认关**（``TRAJECTORY_LLM_STREAM``）：落码时保持全链路行为
#: 零变化；**长期稳态是跑批环境里 export** ``TRAJECTORY_LLM_STREAM=auto``。
#:
#: ⚠️ **代码缺省为什么保持 ``off`` 而不是 ``auto``**：
#:
#: ① **探测按进程缓存**（同一 base_url + model 只探一次）⇒ 生产侧成本
#:    只有「每进程一个极小请求」，不贵。
#: ② 但**传输层失败不缓存**（后端可能只是这一刻不可达）⇒ 单测里每次
#:    ``chat()`` 都会去探一次**真实网络** ⇒ 套件变慢且依赖网络。翻默认
#:    得先把一批测试显式 pin 成 ``stream=False``——那是为默认值服务的改动。
#: ③ **传输方式会改后端的采样路径**（实测同一 prompt 两次输出不同）⇒
#:    全局翻会让**评估链路**的判定跨批次不可比，而可比性是硬要求；
#:    精炼旁挂是可重跑的派生物，对这条的敏感度低得多。
#:
#: ⇒ **能力靠环境变量开，不靠默认值开**：开关是**进程级**的，跑批环境在
#: refine 那个进程里 export，就只作用在精炼这条路上，不用改代码就能分流。
#:
#: ``False`` = 永不发 ``stream``；``None`` = ``auto``（一次极小请求探测
#: 后端能力，进程内缓存）；``True`` = 强制流式（探测只用来决定要不要
#: ``stream_options``，不因探测失败而静默降级）。
DEFAULT_STREAM: bool | None = False

#: **进度心跳**间隔（秒）。流式下每这么久发一条 ``heartbeat``——
#: 长批里「在生成还是卡住」就靠这个节奏回答。事件本身由调用方落盘
#: （见 ``cmd_refine`` 的 ``_progress.jsonl``）。
PROGRESS_HEARTBEAT_S = 5.0

#: 本机 vLLM / llama.cpp 不校验 key 时占位用。**不是**真实凭据。
NO_KEY = "not-needed"

#: 单次请求的输出预算。**默认值是照着推理模型定的，不是照着非推理模型**。
#:
#: 实测（2026-10-09，本机 `MiniMax-M3.1-Flash-Preview`）同一个判断点 ①
#: 的请求，只改这一个数：
#:
#:     max_tokens= 600  finish_reason=length  content=null    （599 tok 全花在思考上）
#:     max_tokens=2048  finish_reason=length  content 有但被截断
#:     max_tokens=8192  finish_reason=stop    content 干净（2096 tok）
#:
#: 原来的 600 是按「回一个几百字的 JSON」估的，而**推理模型的思考与正文
#: 共用同一个预算**：思考没跑完，正文就一个字都吐不出来。而客户端按红线
#: **故意不读** ``reasoning_content``（那是 raw CoT），于是正文为空这件事
#: 最终只表现为一句 ``shape:ValueError``——看不出是「预算不够」还是
#: 「后端坏了」，两者要采取的动作完全不同。
#:
#: 非推理模型用这个值只是白花点额度，不会有别的坏处。
#:
#: ⚠️ **2026-11-17（H-41 · 阶段 1）：8192 → 131072**。
#:
#: ⚠️ **不能设 200000。** 200k 是**输入窗口**；``max_tokens`` 是**输出
#: 预算**，后端上限 128k。写成 200000 的后果是链式的：
#:
#:     resp.status_code >= 400  ⇒ error = "http:400"
#:     4xx 不重试 + 记一次熔断（:class:`CircuitBreaker`，阈值 3）
#:     ⇒ 连续 3 次 400 就熔断整批 ⇒ 之后所有调用直接 ``circuit:open``
#:
#: ⇒ **症状是「判定全空、报表上像 LLM 判不了」，真相是「参数多写了一个
#: 零」。** ⇒ 输出预算设 **131072**（= 128k）。
#:
#: ⚠️ **与 :data:`DEFAULT_TIMEOUT_S` 同 commit**：只抬预算不抬超时 ⇒
#: 100% 的请求超时 ⇒ **静默完整保留原文**（超时走 ``transport:``，不走
#: ``budget:`` ⇒ 精炼层「换大预算重试」不触发）。
#:
#: ⚠️ 这个值与 :data:`MAX_OUTPUT_TOKENS`（硬顶）**故意相同**：两者都是
#: 「后端单请求输出上限」这条线，分成两个数就会出现「默认值比硬顶高」
#: 或「硬顶比默认值高」两种漂移，而两者都会在**某一处**变成 400。
DEFAULT_MAX_TOKENS = 131072

#: **输出预算的硬顶**（H-41）——不是「推荐值」，是「不许再往上抬」的那条线。
#:
#: 为什么要有顶：``max_tokens`` 直接下发后端（:meth:`LLMClient._exchange`），
#: 抬过某些后端的单请求上限 ⇒ **400** ⇒ 客户端按 4xx **不重试**
#: （:meth:`_exchange` 里 4xx 直接 return）⇒ 一次就废；
#: 而连续 4xx 又会**开熔断**（:class:`CircuitBreaker`，阈值 3）⇒
#: **整批判分不可信**，报表上看起来像「LLM 判不了」。
#:
#: ⚠️ 这条线**必须与「换大预算重试」的上界一致**：重试是「换更大的预算
#: 再发一次」，若没有顶，重试会把预算抬到一个后端根本不接受的数 ⇒
#: 把一次可恢复的失败变成一次不可恢复的 400。
MAX_OUTPUT_TOKENS = 131072


class LLMUnavailable(RuntimeError):
    """后端不可达或配置缺失。

    只在**构造**阶段抛出（配置问题，改环境变量即可）。
    请求期的失败不走异常，见 :meth:`LLMClient.complete` 的契约。
    """


class _BudgetExhausted(ValueError):
    """输出预算用尽：``finish_reason == "length"`` 且正文为空。

    **单独一个异常类型，因为处置动作完全不同。** 同一现象在
    ``_BudgetExhausted`` 下要调大 :data:`ENV_MAX_TOKENS`，在普通
    ``ValueError`` 下要去查后端——而混成一句 ``shape:ValueError``
    时，两者看起来一模一样（都是「调用成功、拿不到内容」），
    于是每道题都返回 ``None``，症状像「LLM 判不了」实则预算不够。

    继承 ``ValueError`` 是为了不改动 :meth:`LLMClient.chat` 既有的
    兜底 ``except`` 列表；但 :meth:`chat` **先**接这一类。
    """


@dataclass(frozen=True, slots=True)
class ChatResult:
    """一轮**多轮**对话的结果——:meth:`LLMClient.chat_messages` 的返回类型。

    与 :meth:`LLMClient.chat` 的差别只在**返回得更多**，失败语义一字不差：
    ``content is None`` 与 ``chat`` 返回 ``None`` 同义（判不出来 / 后端
    不可用），调用方一律按 fail-closed 处理。⚠️ 在 agent 循环里尤其不能把
    ``None`` 当成「模型说放弃」——那是两种事实：「没作答」（要重试引导）
    与「答了放弃」（要收口 unresolved）。

    ``usage`` / ``latency_ms`` 是给 ``RunRecord.llm_calls[]`` 账本的
    （方案 13 §3.6）：agent 循环每步一次调用，没有 token 与耗时就**比不出
    批次成本**，而比不出来的 prompt 调优只能停在拍脑袋阶段。
    """

    content: str | None
    #: ``{"prompt_tokens": int, "completion_tokens": int}``。后端没给就是
    #: ``None``——**不补 0**，理由见 :func:`_usage_of`。
    usage: dict[str, int] | None
    latency_ms: int
    #: 与 :attr:`LLMClient.last_error` 同格式（``transport:`` / ``http:`` /
    #: ``shape:`` / ``budget:``）。**空串 = 成功**。
    error: str = ""
    #: 后端回的 ``finish_reason``（H-41）。**空串 = 没读到**。
    #:
    #: ⚠️ **``"length"`` 不是失败，但也不是「完整」**：请求成功、正文非空、
    #: 只是内容在半截处停了。**选行类调用**（refine 层）必须把它当失败
    #: 处理——半个编号表比没有编号表更糟（会选出「半截答案」当整份）。
    #: **散文类调用**（感知层读 JSON、writer 写说明）则可以照常用。
    finish_reason: str = ""


#: **熔断阈值**：连续 N 次「不可重试的 4xx」⇒ 判定「本批 LLM 不可用」。
#:
#: ⚠️ **为什么是 3**：401 这类失败**重发一次结果一样**（key 错了）⇒
#: 连着 3 次还错就不是偶发，是**配置/后端真的坏了** ⇒ 继续发只是把
#: 每一道题都拖到超时（all80 批次里 401 期间 **170 次**空请求、
#: 判分全程 fail-closed，而那批的字节量占全批 **35 %**——结构完整、
#: 看着最像正常轨迹、实则判分不可信）。
#:
#: 阈值取 3 而不是 1：偶发一次 4xx（后端重启、网关抖动）不该让整批判废。
CIRCUIT_BREAKER_THRESHOLD = 3

#: **不计入熔断的 4xx**：它们说的是「慢一点 / 再等会儿」，不是「你错了」。
#:
#: - ``408`` Request Timeout：请求超时⇒换个时间能成；
#: - ``429`` Too Many Requests：**限流**⇒退避后能成。
#:
#: ⚠️ 把 429 算进熔断会让「后端限流」被误判成「后端坏了」⇒
#: 整批判分不可信——**判错的代价比多发几次请求大得多**。
NON_TRIPPING_4XX: frozenset[int] = frozenset({408, 429})


def _quota_exhausted(response: Any) -> bool:
    """Inspect a bounded error in memory. Never copy provider messages into telemetry."""
    if response.status_code not in (402, 403, 429):
        return False
    try:
        # Streaming responses have not been read at this point.
        if hasattr(response, "iter_bytes"):
            block = next(iter(response.iter_bytes(chunk_size=8192)), b"")
            text = block[:8192].decode("utf-8", errors="replace")
        else:
            text = json.dumps(response.json(), ensure_ascii=False)[:8192]
        try:
            payload = json.loads(text)
            error = payload.get("error", payload) if isinstance(payload, dict) else payload
            text = json.dumps(error, ensure_ascii=False)
        except ValueError:
            pass
        return any(token in text.lower() for token in (
            "insufficient_quota", "insufficient_balance", "billing_hard_limit_reached",
            "exceeded your current quota", "insufficient balance", "quota exhausted",
            "credit balance is too low", "套餐用量上限", "已达到用量上限", "额度已用尽", "额度耗尽", "余额不足", "额度不足",
            "购买积分补充用量",
        ))
    except Exception:
        return False


class CircuitBreaker:
    """**连续 4xx ⇒ 熔断**（2026-11-11，H-31 · all80 事故 P1-3）。

    熔断的语义是「**别再发了**」，不是「重试」——
    :meth:`LLMClient._exchange` 对 4xx **不重试**那个决策是对的
    （key 错了重发无用），缺的是「**别再发**」。

    ⚠️ **为什么熔断器是独立对象、而不是客户端的一个字段**：
    客户端是**每 task 一个**（见 :func:`trajectory_pipeline.perception.factory.build_perceptor`
    与 CLI 的 rationale writer），而熔断要拦的是**整批**——
    all80 那 170 次 401 是**跨 6 条 task** 打空的，逐 task 计数拦不住。
    ⇒ 熔断器由**批次层**建一个，传给这一批的每个客户端。

    ⚠️ **fail-closed**：熔断打开后 :meth:`LLMClient.chat` 返回 ``None``
    （**不是抛异常**）——本模块的契约是「失败不是异常，是返回值」
    （见模块 docstring 第 1 条），而调用方（感知层）的契约是 I4
    fail-closed，它需要「判不出来」这个信号。
    """

    def __init__(self, threshold: int = CIRCUIT_BREAKER_THRESHOLD) -> None:
        #: 连续失败几次就熔断。**至少 1**（0 会让第一次失败就熔断，
        #: 而 :meth:`record_4xx` 自己会挡掉非正阈值）。
        self.threshold = max(1, int(threshold))
        #: 当前连续失败数。
        self.consecutive_4xx = 0
        #: 熔断发生时**最后那个** 4xx 的状态码（诊断用；0 = 没熔断过）。
        self.last_status = 0
        #: 熔断发生过几次（**只增不减**——它是「这批出过事」的读数）。
        self.tripped = 0
        self.quota_exhausted = False

    @property
    def open(self) -> bool:
        """熔断是否已打开。**打开 ⇒ 后续调用一律不发请求**。"""
        return self.quota_exhausted or self.consecutive_4xx >= self.threshold

    def trip_quota(self, status: int) -> None:
        self.last_status = status
        self.tripped = max(1, self.tripped)
        self.quota_exhausted = True

    def record_response(self, response: Any) -> None:
        if _quota_exhausted(response):
            self.trip_quota(response.status_code)
        else:
            self.record_4xx(response.status_code)

    def record_4xx(self, status: int) -> None:
        """记一次「不可重试的 4xx」。"""
        if status in NON_TRIPPING_4XX:
            return
        self.consecutive_4xx += 1
        self.last_status = int(status)
        if self.open and self.tripped == 0:
            self.tripped = 1

    def record_ok(self) -> None:
        """记一次成功。**连续计数清零**（后端恢复了 ⇒ 前面的失败不算数）。"""
        self.consecutive_4xx = 0

    def reset(self) -> None:
        """手动复位（操作员修好配置后重跑时用）。"""
        self.consecutive_4xx = 0
        self.last_status = 0
        self.quota_exhausted = False

    def reason(self) -> str:
        """一句话说明熔断原因（进日志与存档）。"""
        if not self.open:
            return ""
        if self.quota_exhausted:
            return "LLM 额度耗尽"
        return (f"LLM 熔断：连续 {self.consecutive_4xx} 次 4xx"
                f"（最后 http:{self.last_status}）")


# ════════════════════════════════════════════════════════════════════
# 失败归因：错误码 → 分类 / 一句话说明
# ════════════════════════════════════════════════════════════════════
#
# ⚠️ **这里是错误码语义的唯一真源**。错误码的形状由
# :meth:`LLMClient._exchange` 决定（``circuit:`` / ``budget:`` /
# ``shape:`` / ``http:<status>`` / ``transport:<ExcType>``），而
# 「这个码意味着什么」只有这里知道。下游（scorer / scout / 报告侧）
# **只消费分类**，不许各造一份码表——抄两份必然漂，而漂了的代价是
# 「后端 500」与「后端超时」在报告上长得一模一样（2026-11-11 那批
# 578 次失败全被压成一句「LLM 返回空」，就是这个漂）。

#: 没失败（错误码为空串）。
LLM_FAILURE_NONE = ""
#: 熔断打开——别再发了。
LLM_FAILURE_CIRCUIT = "circuit"
#: ``max_tokens`` 用尽（推理模型的思考与正文共用这一个预算）。
LLM_FAILURE_BUDGET = "budget"
#: 200 但结构不对 / 正文为空。
LLM_FAILURE_SHAPE = "shape"
#: 4xx（除 429/408）——请求本身的问题（key 错、模型名错、参数错）。
LLM_FAILURE_CLIENT = "client"
#: 5xx——后端过载 / 崩溃。
LLM_FAILURE_SERVER = "server"
#: 429 限流——**可能自愈**，退避后还有机会。
LLM_FAILURE_RATE_LIMIT = "rate_limit"
#: 408 或传输层超时。
LLM_FAILURE_TIMEOUT = "timeout"
#: 连不上 / DNS 等传输层失败（非超时）。
LLM_FAILURE_TRANSPORT = "transport"
#: 认不出的码——**不猜**，按 unknown 报。
LLM_FAILURE_UNKNOWN = "unknown"


def classify_llm_failure(code: str) -> str:
    """错误码 → 归因分类。

    Args:
        code: :attr:`LLMClient.last_call_error` 的值（空串 = 没失败）。

    Returns:
        :data:`LLM_FAILURE_*` 之一。**认不出的码返回**
        :data:`LLM_FAILURE_UNKNOWN`——不猜它属于哪一类（猜了就会把
        「后端挂了」说成「参数错了」，处置方向正好相反）。
    """
    c = (code or "").strip()
    if not c:
        return LLM_FAILURE_NONE
    if c == "circuit:open":
        return LLM_FAILURE_CIRCUIT
    if c.startswith("budget:"):
        return LLM_FAILURE_BUDGET
    if c.startswith("shape:"):
        return LLM_FAILURE_SHAPE
    if c.startswith("http:"):
        try:
            status = int(c.split(":", 1)[1])
        except ValueError:
            return LLM_FAILURE_UNKNOWN
        if status == 429:
            return LLM_FAILURE_RATE_LIMIT
        if status == 408:
            return LLM_FAILURE_TIMEOUT
        if 400 <= status < 500:
            return LLM_FAILURE_CLIENT
        if status >= 500:
            return LLM_FAILURE_SERVER
        return LLM_FAILURE_UNKNOWN
    if c.startswith("transport:"):
        if "timeout" in c.lower():
            return LLM_FAILURE_TIMEOUT
        return LLM_FAILURE_TRANSPORT
    return LLM_FAILURE_UNKNOWN


def describe_llm_failure(code: str) -> str:
    """错误码 → 一句中文说明（进 reason / 报告 / 存档）。

    空码 → 「LLM 返回空」——**保留旧口径**：调用点（与既有测试）认这句，
    而「为什么返回空」由码本身说明（带码时才有）。
    """
    kind = classify_llm_failure(code)
    c = (code or "").strip()
    if kind == LLM_FAILURE_NONE:
        return "LLM 返回空"
    if kind == LLM_FAILURE_CIRCUIT:
        return f"LLM 熔断（{c}）"
    if kind == LLM_FAILURE_BUDGET:
        return f"LLM 预算耗尽（{c}）"
    if kind == LLM_FAILURE_SHAPE:
        return f"LLM 返回形状异常（{c}）"
    if kind == LLM_FAILURE_CLIENT:
        return f"LLM 请求被拒（{c}）"
    if kind == LLM_FAILURE_SERVER:
        return f"LLM 后端错误（{c}）"
    if kind == LLM_FAILURE_RATE_LIMIT:
        return f"LLM 后端限流（{c}）"
    if kind == LLM_FAILURE_TIMEOUT:
        return f"LLM 调用超时（{c}）"
    if kind == LLM_FAILURE_TRANSPORT:
        return f"LLM 连接失败（{c}）"
    return f"LLM 调用失败（{c}）"


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """后端连接参数。``api_key`` 刻意不进 ``__repr__``。"""

    base_url: str
    model: str
    api_key: str = field(repr=False, default=NO_KEY)
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = 2
    temperature: float = 0.0
    max_tokens: int = DEFAULT_MAX_TOKENS
    #: 流式开关：``False`` = 永不发 ``stream``；``None`` = ``auto``（探测
    #: 后端能力后决定）；``True`` = 强制流式。默认见
    #: :data:`DEFAULT_STREAM`（**关**）。
    stream: bool | None = DEFAULT_STREAM
    #: 流式的**段间空闲**预算（秒）。⚠️ 总时限仍是 :attr:`timeout_s`——
    #: 两个都要有：只有空闲预算的话，一个每秒吐一个 token 的请求可以跑
    #: 几小时；只有总时限的话，卡死要等满 600s 才被发现。
    idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S
    #: **熔断阈值**（H-31）。连续这么多次不可重试的 4xx ⇒ 熔断。
    #: 客户端**不自带**这个判据——它由批次层建的 :class:`CircuitBreaker`
    #: 持有（一个批次一个），配置里的这个数只是它的**默认值**。
    circuit_breaker_threshold: int = CIRCUIT_BREAKER_THRESHOLD

    def __repr__(self) -> str:
        # 覆盖 dataclass 生成的 repr：它会把 api_key 打进 repr，
        # 而 config 一旦被 log 或 traceback 带出去就等于泄漏凭据。
        return (
            f"LLMConfig(base_url={self.base_url!r}, model={self.model!r}, "
            f"api_key=<redacted>, timeout_s={self.timeout_s})"
        )

    @property
    def endpoint(self) -> str:
        """chat-completions 完整地址。容忍尾斜杠与缺 ``/v1`` 两种写法。"""
        base = self.base_url.rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        return f"{base}/chat/completions"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> LLMConfig:
        """从环境变量读配置。**缺 base_url 或 model 即报错，不猜。**

        与 ``OBSCURA_EXE`` 同一条纪律：猜一个默认端点意味着「配置错了
        但程序照跑」，而它连的是哪台机器只有猜的人才知道——这类失败会
        一路静默到「判定全是 None」，报表上看起来像 LLM 判不了，
        实际是根本没连上。
        """
        e = os.environ if env is None else env
        base_url = (e.get(ENV_BASE_URL) or "").strip()
        model = (e.get(ENV_MODEL) or "").split(";", 1)[0].strip()
        missing = [
            n for n, v in ((ENV_BASE_URL, base_url), (ENV_MODEL, model)) if not v
        ]
        if missing:
            raise LLMUnavailable(
                f"LLM 后端未配置：缺少环境变量 {'、'.join(missing)}。"
                f"本项目**不提供默认端点**——猜一个的后果是判定全部落 None，"
                f"而报表上看不出「没连上」与「判不了」的区别。"
            )
        raw_timeout = (e.get(ENV_TIMEOUT_S) or "").strip()
        try:
            timeout = float(raw_timeout) if raw_timeout else DEFAULT_TIMEOUT_S
        except ValueError as exc:
            raise LLMUnavailable(f"{ENV_TIMEOUT_S}={raw_timeout!r} 不是数字") from exc
        if timeout <= 0:
            raise LLMUnavailable(f"{ENV_TIMEOUT_S}={timeout} 必须为正")
        raw_tokens = (e.get(ENV_MAX_TOKENS) or "").strip()
        try:
            tokens = int(raw_tokens) if raw_tokens else DEFAULT_MAX_TOKENS
        except ValueError as exc:
            raise LLMUnavailable(f"{ENV_MAX_TOKENS}={raw_tokens!r} 不是整数") from exc
        if tokens <= 0:
            raise LLMUnavailable(f"{ENV_MAX_TOKENS}={tokens} 必须为正")
        raw_stream = (e.get(ENV_STREAM) or "").strip().lower()
        if raw_stream in ("", "off", "0", "false"):
            stream: bool | None = False
        elif raw_stream == "auto":
            stream = None
        elif raw_stream in ("on", "1", "true"):
            stream = True
        else:
            # 猜一个的后果是「以为开了流式」或「以为关了」，两种都不报错。
            raise LLMUnavailable(
                f"{ENV_STREAM}={raw_stream!r} 只能是 off / auto / on"
            )
        raw_idle = (e.get(ENV_IDLE_TIMEOUT_S) or "").strip()
        try:
            # 缺省值**跟着总时限收口**（min）：把 TIMEOUT_S 调到 1 做快速
            # 失败测试是常见操作，不该再被迫配一个 idle。显式配置比总时限
            # 还长仍然报错——那是真矛盾。
            idle = (
                float(raw_idle) if raw_idle
                else min(DEFAULT_IDLE_TIMEOUT_S, timeout)
            )
        except ValueError as exc:
            raise LLMUnavailable(
                f"{ENV_IDLE_TIMEOUT_S}={raw_idle!r} 不是数字"
            ) from exc
        if idle <= 0:
            raise LLMUnavailable(f"{ENV_IDLE_TIMEOUT_S}={idle} 必须为正")
        if idle > timeout:
            # 空闲预算比总时限还长 ⇒ 总时限永远先到 ⇒ 配置自相矛盾。
            raise LLMUnavailable(
                f"{ENV_IDLE_TIMEOUT_S}={idle} 不能大于 "
                f"{ENV_TIMEOUT_S}={timeout}：空闲预算比总时限还长，"
                f"总时限永远先到"
            )
        raw_cb = (e.get(ENV_CIRCUIT_THRESHOLD) or "").strip()
        try:
            threshold = int(raw_cb) if raw_cb else CIRCUIT_BREAKER_THRESHOLD
        except ValueError as exc:
            raise LLMUnavailable(
                f"{ENV_CIRCUIT_THRESHOLD}={raw_cb!r} 不是整数"
            ) from exc
        if threshold <= 0:
            raise LLMUnavailable(f"{ENV_CIRCUIT_THRESHOLD}={threshold} 必须为正")
        return cls(
            base_url=base_url,
            model=model,
            api_key=(e.get(ENV_API_KEY) or "").strip() or NO_KEY,
            timeout_s=timeout,
            max_tokens=tokens,
            stream=stream,
            idle_timeout_s=idle,
            circuit_breaker_threshold=threshold,
        )

    @classmethod
    def escalate_from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        base: "LLMConfig | None" = None,
    ) -> "LLMConfig | None":
        """读升配后端配置（方案 13 §3.5 G2，A2a-4）。

        三态语义，与主后端的「缺件即报错」同纪律但**多一个「没配」档**——
        升配是能力不是依赖（§3.5），未配置不 fail：

        - 三个键**一个都没配** → ``None`` = 无升配。EscalateModel 处置
          降级为只落事件不切后端，agent 循环在 ``escalate=None`` 时本来就
          这么跑（``_maybe_escalate``），所以这里返回 None 是**闭环的**，
          不是半个状态；
        - BASE_URL 与 MODEL**只配了一半** → 抛 :class:`LLMUnavailable`。
          半配是配置错误：用户显然**想**升配但没配齐，静默当无升配处理，
          那一半配置就成了永远没人读的尸体——而想升配的人看到「升配没
          生效」时不会去查「是不是只配了一半」；
        - API_KEY 没配 → :data:`NO_KEY` 占位（与主后端同款：本机
          vLLM / llama.cpp 不校验 key）。

        ``base`` 给了就**继承 ``timeout_s`` / ``max_tokens``**：升配后端
        接的是同一类请求（agent 动作指令 + 推理模型的思考预算），主后端
        上校准过的输出预算原样带过去。继承的是「已校准值」而不是
        「类默认值」——升配通常是远端大模型，烧的每一 token 都更贵，
        预算被类默认值悄悄放大或缩小的代价都是真金白银。timeout 同理：
        主后端这一侧的超时是**跑批校准值**（H-41 后为 600s），升配后端
        接的是同一类请求，不该比它更松。
        """
        e = os.environ if env is None else env
        base_url = (e.get(ENV_ESCALATE_BASE_URL) or "").strip()
        model = (e.get(ENV_ESCALATE_MODEL) or "").strip()
        api_key = (e.get(ENV_ESCALATE_API_KEY) or "").strip() or NO_KEY
        if not base_url and not model and api_key == NO_KEY:
            return None
        missing = [
            n for n, v in (
                (ENV_ESCALATE_BASE_URL, base_url),
                (ENV_ESCALATE_MODEL, model),
            )
            if not v
        ]
        if missing:
            raise LLMUnavailable(
                f"升配后端配置不完整：缺少环境变量 {'、'.join(missing)}。"
                f"三个 {ENV_ESCALATE_BASE_URL.rsplit('_BASE_URL', 1)[0]}_* 键"
                f"要么全配、要么全不配——只配一半说明想升配但没配齐，"
                f"静默当无升配处理，已配的那一半就成了没人读的尸体配置。"
            )
        kwargs: dict[str, Any] = {}
        if base is not None:
            # 升配后端接的是同一类请求：超时/输出预算/**流式开关与空闲
            # 预算**都继承主后端——升配侧比主侧更松或更严都会让同一批
            # 里的账不可比。
            kwargs.update(
                timeout_s=base.timeout_s,
                max_tokens=base.max_tokens,
                stream=base.stream,
                idle_timeout_s=base.idle_timeout_s,
            )
        return cls(base_url=base_url, model=model, api_key=api_key, **kwargs)


@dataclass(frozen=True, slots=True)
class StreamSupport:
    """后端流式能力（一次探测的结论）。

    ⚠️ ``usage`` 与 ``supported`` 是**两个事实**：后端能流式不等于它会
    在流里回 ``usage``。后者决定账本里有没有 token 数——没探到就不发
    ``stream_options``，宁可记 ``None``，也不换一个 400。
    """

    supported: bool
    usage: bool = False
    #: 不支持时的原因码（``off`` / ``json_only`` / ``http:400`` /
    #: ``transport:...``）。排障用，不进任何账本。
    reason: str = ""


#: 进程内能力缓存：``(base_url, model) -> StreamSupport``。
#:
#: 为什么缓存：能力是**部署属性**（同一台机器同一个模型），不是每次
#: 调用的变量；每个 ``LLMClient`` 是每 task 一个，不缓存就等于一批里
#: 每题探一次。进程重启重探（后端换了配置要重启进程才生效）。
#:
#: ⚠️ **传输层失败不缓存**：后端可能只是这一刻不可达，缓存住就把整批
#: 的流式能力永久降级了——那正是「一次抖动毁掉一批数据」的形状。
_STREAM_SUPPORT: dict[tuple[str, str], StreamSupport] = {}
_STREAM_SUPPORT_LOCK = threading.Lock()


def probe_stream_support(
    cfg: LLMConfig,
    *,
    timeout_s: float | None = None,
) -> StreamSupport:
    """用一次极小请求探测后端是否支持 SSE 流式（以及 usage 尾帧）。

    - **不走熔断、不重试、不记任何账**：探测失败只说明「这次没探明白」，
      不是后端坏了，更不该推进熔断计数。
    - 先带 ``stream_options.include_usage``；后端不认这个字段（400/422）
      就去掉再探一次——「能流式」与「流里给 usage」是两件事。
    - ``max_tokens=1``：推理模型的思考会吃光预算、正文为空，**这不影响
      判定**——这里只关心 HTTP 形态（SSE / JSON / 4xx），不关心内容。
    """
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - 环境问题
        raise LLMUnavailable("需要 httpx>=0.27") from exc
    read = timeout_s if timeout_s is not None else min(30.0, cfg.idle_timeout_s)
    timeout = httpx.Timeout(
        connect=min(10.0, read), read=read, write=10.0, pool=10.0,
    )
    base: dict[str, Any] = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": "ping"}],
        "temperature": 0.0,
        "max_tokens": 1,
        "stream": True,
    }
    headers = {"Content-Type": "application/json"}
    if cfg.api_key and cfg.api_key != NO_KEY:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    for with_usage in (True, False):
        payload = dict(base)
        if with_usage:
            payload["stream_options"] = {"include_usage": True}
        try:
            with httpx.Client(timeout=timeout) as c:
                resp = c.post(cfg.endpoint, json=payload, headers=headers)
        except Exception as exc:
            return StreamSupport(False, False, f"transport:{type(exc).__name__}")
        if resp.status_code >= 500:
            return StreamSupport(False, False, f"http:{resp.status_code}")
        if resp.status_code >= 400:
            # 只有 400/422 可能是「不认 stream_options」；401/404 去掉
            # 那个字段也一样，再探一次纯属浪费。
            if _quota_exhausted(resp):
                return StreamSupport(False, False, f"quota:{resp.status_code}")
            if with_usage and resp.status_code in (400, 422):
                continue
            return StreamSupport(False, False, f"http:{resp.status_code}")
        if _is_json_response(resp):
            # 后端/代理忽略了 stream，整份 JSON 回包 ⇒ 按不支持处理，
            # 走非流式（非流式解析路径已经验证过）。
            return StreamSupport(False, False, "json_only")
        text = resp.text or ""
        if "data:" not in text:
            return StreamSupport(False, False, "no_sse")
        return StreamSupport(True, _saw_usage_frame(text), "")
    return StreamSupport(False, False, "http:400")


def _saw_usage_frame(text: str) -> bool:
    """SSE 正文里有没有一帧带 ``usage``（探测用，宽松解析）。"""
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        chunk = line[5:].strip()
        if not chunk or chunk == "[DONE]":
            continue
        try:
            obj = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(obj, Mapping) and obj.get("usage") is not None:
            return True
    return False


def _retryable(error: str) -> bool:
    """这个失败码值不值得重试（与旧控制流**逐字等价**，只是显式化）。

    - ``transport:`` ⇒ 重试（连接抖动 / 超时 / 后端重启）；
    - ``http:5xx`` ⇒ 重试（后端过载 / 崩溃）；
    - ``http:4xx`` ⇒ **不重试**（401 key 错 / 404 模型名错 / 400 参数错，
      重发结果一样），含 408/429：它们由熔断阈值豁免，但等一个超时不如
      让批次继续；
    - ``budget:`` / ``shape:`` ⇒ **不重试**（换预算、重发都改不了结论）。
    """
    if error.startswith("transport:"):
        return True
    if error.startswith("http:"):
        try:
            return int(error.split(":", 1)[1]) >= 500
        except ValueError:
            return False
    return False


class LLMClient:
    """同步 HTTP 客户端。协议 :class:`chat`。

    刻意**同步**：W3 的调用点全在 ``async def`` 里但都是串行的
    （一道题答完才问下一道），引入异步只会让「超时/重试/降级」
    三个 fail-closed 分支各自多一套异常路径。
    """

    def __init__(
        self,
        cfg: LLMConfig,
        *,
        breaker: CircuitBreaker | None = None,
        progress: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self._client: Any = None  # 懒建，见 _ensure_client
        #: **熔断器**（H-31）。不给就自带一个——但**自带的那个只管
        #: 这一个客户端**，而客户端是**每 task 一个** ⇒ 跨 task 的
        #: 连续失败拦不住（all80 那 170 次 401 就是跨 task 打空的）。
        #: ⇒ **批次层必须显式传一个共享的进来**。
        self.breaker = breaker if breaker is not None else CircuitBreaker(
            cfg.circuit_breaker_threshold
        )
        #: 上一次失败的**简短原因**，供排障。不含响应体、不含 key——
        #: 后端回的错误正文偶尔带凭据片段，而异常与诊断都会进日志。
        self.last_error: str = ""
        #: **最近一次调用**的账本读数（2026-11-05，P0-1）。``chat`` 与
        #: ``chat_messages`` 每次调用后都会刷新这三个字段，供不走
        #: ``ChatResult`` 的调用点（感知层、rationale writer）把成本汇入
        #: ``RunRecord.llm_calls``。
        #:
        #: ⚠️ **它们只描述「本客户端最近一次调用」**：同一个客户端被两个
        #: 线程并发使用时会互相覆盖。并发调用点必须各用各的客户端
        #: （writer 与 reflection 已按此拆分，见 ``executor/cli.py``）。
        self.last_latency_ms: int = 0
        #: ``{"prompt_tokens": int, "completion_tokens": int}``；后端没给
        #: 就是 ``None``——**不补 0**，与 :func:`_usage_of` 同口径。
        self.last_usage: dict[str, int] | None = None
        #: 最近一次调用的错误码（空串 = 成功）。与 :attr:`last_error` 的
        #: 区别：后者只在失败时写、成功不清空（排障语义），这里每次都写。
        self.last_call_error: str = ""
        #: 最近一次调用**后端回的** ``finish_reason``（H-41）。
        #:
        #: ⚠️ **为什么单开一个字段**：``last_call_error`` 只说「这次失败
        #: 没有」，而 ``finish_reason == "length"`` 且正文非空是**第三种
        #: 事实**——请求成功、正文有、但**内容在半截处停了**。此前它
        #: 被算作「干净的成功」⇒ 截断混进输出而账本上看不出来。
        #:
        #: 语义：**每次调用前清空**；只有真的读到响应体才写值
        #: （传输失败 / 4xx / 熔断 ⇒ 空串）。
        self.last_finish_reason: str = ""
        #: **进度钩子**（可选）。每次尝试的开始 / 结束发一条事件。
        #:
        #: 为什么要有它：长批跑到一半「卡在第几次调用」只能靠这个通道
        #: 回答——旁挂是**整份档案算完才写**（中途不落半份），stdout 被
        #: 重定向时又是块缓冲，两者叠加就是「进程活着，但外面一无所知」。
        #:
        #: ⚠️ **钩子抛异常必须吞掉**：诊断通道坏了不能打断批次。
        self.progress = progress
        #: **最近一次调用的流式读数**（空 dict = 没走流式）。
        #:
        #: ``{"streamed", "ttft_ms", "stream_chunks", "max_gap_ms",
        #: "usage_in_stream"}``。
        #: ⚠️ ``stream_chunks`` = **收到的 data 帧数**（含思考帧——思考帧读进来就丢，
        #: 只算活性）；``ttft_ms`` = 第一个字节到达的时间（流式下通常只有
        #: 预填充那几秒，**不含**整段生成）。
        #: ``usage_in_stream`` 说的是「流里收到了 usage 帧」——False ⇒ 账本
        #: 的 token 数会是 ``None``（没要或没给），不是 0。
        #: 由 :meth:`_exchange` 每次调用前清空；账本只在 ``streamed`` 为真时
        #: 抄进 ``llm_calls[]``——**缺键 = 非流式**，那是一个事实，不是缺数据。
        self.last_stream_stats: dict[str, Any] = {}
        #: **最近一次调用真正发了几个 HTTP 请求**（含客户端内部重试）。
        #:
        #: 为什么单独记：账本里的 ``retried`` 只说「精炼层换预算重试过」，
        #: **客户端自己的重试不在其中**——2026-12-03 实测：一条 620.9s 的
        #: 调用**推算**是「600s 超时 + 重发成功」（按 600s 超时 + 2s 退避
        #: + 成功的重发推算），而当时账上 ``retried`` 是 0 ⇒ 「57 次请求」
        #: 少算了真实发出的请求数，多花的那 620s 在账上**看不出来**。
        #: 这个字段补的就是那一段——**下次它就是实测而不是推算**。
        self.last_attempts: int = 0

    def __repr__(self) -> str:
        return f"LLMClient({self.cfg!r})"

    def _emit(self, event: str, **fields: Any) -> None:
        """发一条进度事件。**钩子异常一律吞掉**。

        这个通道是给运营看「卡在哪」的，它自己不能成为新的失败点——
        一个写满的磁盘不该让整批精炼失败。事件的形状见
        :meth:`_emit_attempt_end` 与 ``cmd_refine`` 的进度日志。
        """
        if self.progress is None:
            return
        try:
            self.progress({"event": event, **fields})
        except Exception:  # noqa: BLE001 - 诊断通道不得打断批次
            return

    def _emit_attempt_end(
        self,
        *,
        attempt: int,
        started: float,
        error: str,
        finish_reason: str = "",
    ) -> None:
        """一次尝试结束时的事件（成功与失败都发）。

        ``latency_ms`` 是**本次尝试**的耗时（不是整个 ``chat``）——重试时
        外面看到的是三条，而不是一条被拉长的账。流式读数从
        :attr:`last_stream_stats` 取；非流式时 ``ttft_ms`` 为 ``None``、
        ``stream_chunks`` / ``max_gap_ms`` 为 0。
        """
        stats = self.last_stream_stats
        self._emit(
            "attempt_end",
            attempt=attempt,
            ok=not error,
            error=error,
            latency_ms=int((time.perf_counter() - started) * 1000),
            stream=bool(stats.get("streamed")),
            ttft_ms=stats.get("ttft_ms"),
            stream_chunks=int(stats.get("stream_chunks") or 0),
            max_gap_ms=int(stats.get("max_gap_ms") or 0),
            finish_reason=finish_reason,
        )

    # ── 能力自述 ──────────────────────────────────────────────────

    def health(self) -> tuple[bool, str]:
        """连通性自述。不发请求——只校验配置齐全。

        真正的「后端活着吗」要发一次请求才知道，而那属于
        :meth:`complete` 的失败语义，不该由 health 代劳。
        """
        return True, f"{self.cfg.model} @ {self.cfg.base_url}"

    # ── 主入口 ────────────────────────────────────────────────────

    def chat(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
    ) -> str | None:
        """发一轮对话，返回**模型原文**，或 ``None``（不可用）。

        返回原文而不是解析后的结构体：本模块不懂「什么是 judgment」，
        那是 :mod:`~trajectory_pipeline.llm.schema_parse` 与感知层的事。
        中间这层一旦替调用方猜结构，解析失败就会退化成「悄悄少一个字段」。

        ``max_tokens`` **默认走 :attr:`LLMConfig.max_tokens`，不给函数签名
        一个数字默认值**。给了的话调用点就会各写各的（本项目就曾写死 600），
        而推理模型思考与正文共用这一个预算，写死的数字必然在某个后端上
        不够——症状是「正文为空」，不是「这个数小了」，所以没人会去改它。
        传 ``None`` 之外的整数只为**排查**用（量边界），生产调用点不该带它。

        .. note::

           2026-10-17 A2a-1：请求循环抽到 :meth:`_exchange`，本方法成了
           薄壳（组装两条消息 + 取 ``content``）。**外部契约一字未动**
           ——十一道判断题与 ``FakeLLM`` 都还走这里。
        """
        started = time.perf_counter()
        content, usage, error = self._exchange(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
        )
        self.last_latency_ms = int((time.perf_counter() - started) * 1000)
        self.last_usage = usage
        self.last_call_error = error
        if error:
            # 只在失败时写：``last_error`` 的语义是「上一次失败的原因」，
            # 成功不清空（原实现即是如此，diag 路径依赖这个语义）。
            self.last_error = error
        return content

    def chat_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None = None,
    ) -> ChatResult:
        """发一轮**多轮**对话。agent 循环（方案 13 §3.2）的调用入口。

        与 :meth:`chat` 是**同一个出口、同一套失败语义**，差别只有两点：
        消息由调用方给全、返回值多带账本字段。十一道判断题仍走 ``chat``
        （单轮两消息形态被它们共用，不动）。

        三个刻意的设计：

        1. **不加 ``tools`` / ``tool_choice``。** D-B1 拍板用 JSON 动作
           指令走文本通道：原生 tool_calls 要改 payload 与响应解析两处，
           而 P3 视图由 ``views.py`` 从 Action 渲染，JSON 指令经
           Action→ActionView 与 scripted **完全同形**，P3 契约零风险。
        2. **``messages`` 原样透传**（OpenAI 形态的 ``{role, content}``）。
           客户端不合并 system、不裁剪历史——那是 agent_loop 的事。在这里
           加工会让「模型实际看到了什么」有**两份真相**：一份在调用方
           组装的列表里，一份在客户端加工之后。
        3. **失败不抛，仍是返回值。** 与 :meth:`chat` 同一条纪律（模块头
           第 1 条）：调用方要的是「判不出来」这个信号，不是异常。

        ⚠️ ``content is None`` 时账本里 ``usage`` 也必然是 ``None``
        ——一次没跑完的请求没有可信的 token 数。
        """
        started = time.perf_counter()
        content, usage, error = self._exchange(messages, max_tokens=max_tokens)
        latency_ms = int((time.perf_counter() - started) * 1000)
        # 与 ``chat`` 共用同一组「最近一次调用」读数：本方法虽自带
        # ``ChatResult``，但把字段刷新一遍，客户端上就不会残留上一条
        # 单轮调用的旧数。
        self.last_latency_ms = latency_ms
        self.last_usage = usage
        self.last_call_error = error
        if error:
            self.last_error = error
        return ChatResult(
            content=content,
            usage=usage,
            latency_ms=latency_ms,
            error=error,
            finish_reason=self.last_finish_reason,
        )

    # ── 内部 ──────────────────────────────────────────────────────

    def _exchange(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        max_tokens: int | None,
    ) -> tuple[str | None, dict[str, int] | None, str]:
        """发一轮请求，返回 ``(content, usage, error)``。

        :meth:`chat` 与 :meth:`chat_messages` **共用这一份**重试与失败分类：
        它们只有「消息从哪来」「返回多少」两点不同，而重试策略分叉的后果
        是「某一类失败只在其中一条路径上被正确处理」——这类缺陷要等真实
        后端出状况才暴露，代价是一次批次。
        """
        # ⚠️ **每次调用前清空**（H-41）：``last_finish_reason`` 描述的是
        # 「最近一次调用后端回了什么」，而失败路径大多拿不到响应体 ⇒
        # 留着上一次的 ``"length"`` 会把「这一次正常」说成「这一次被截断」。
        self.last_finish_reason = ""
        # 流式读数同款：不重置就会把上一次的 TTFT / 帧数贴到这一次的账上。
        self.last_stream_stats = {}
        # 客户端内部重试**真实发出了几个请求**——账本要看得见（见
        # :attr:`last_attempts`）。
        self.last_attempts = 0
        if not messages:
            # 调用方的装配错误，不是后端的问题。发一次 90s 超时只为
            # 换一个 400，不值。
            self._emit("call_skipped", reason="empty_messages")
            return None, None, "shape:empty_messages"
        if self.breaker.open:
            # ⚠️ **熔断已打开 ⇒ 一个请求都不发**（H-31 · all80 事故 P1-3）。
            #
            # all80 批次里 401 从 08:48:39 持续到收尾，共 **170 次**空请求
            # ——每次都等一个超时。⇒ 判分全程 fail-closed，那批的
            # ``unresolved`` 占 83 %、**字节量占全批 35 %**：结构完整、
            # 看着最像正常轨迹、实则判分不可信。
            #
            # ⚠️ **fail-closed，不抛异常**：本模块的契约是「失败不是异常，
            # 是返回值」（模块 docstring 第 1 条），调用方（感知层）的
            # 契约是 I4 fail-closed，它需要「判不出来」这个信号。
            # ⇒ 返回 ``None`` + ``circuit:open``，而 ``circuit:open``
            # 会原样进 ``llm_calls[].error`` ⇒ 读档的人看得见
            # 「**不是判不了，是熔断了**」。
            self._emit("call_skipped", reason="circuit_open")
            return None, None, "circuit:open"
        payload = {
            "model": self.cfg.model,
            "messages": list(messages),
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key and self.cfg.api_key != NO_KEY:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"

        # 走不走流式是**本次调用**的决定；探测结果进程内缓存（见
        # :func:`probe_stream_support`）。``stream=off`` 时零开销。
        support = self._stream_support()
        error = ""
        for attempt in range(self.cfg.max_retries + 1):
            if self.breaker.open:
                return None, None, "circuit:open"
            attempt_started = time.perf_counter()
            self.last_attempts = attempt + 1
            self._emit(
                "call_start",
                attempt=attempt + 1,
                stream=support.supported,
                max_tokens=payload["max_tokens"],
            )
            try:
                if support.supported:
                    content, usage, error, stats = self._attempt_stream(
                        payload, headers, support,
                    )
                else:
                    content, usage, error, stats = self._attempt_post(
                        payload, headers,
                    )
            except Exception as exc:      # pragma: no cover - 兜底
                # 两个 ``_attempt_*`` 都已把失败折成返回值；漏到这里的
                # 只剩没预料的装配错误。仍按传输层失败处理：重试有意义，
                # 且不把整批带崩（模块头第 1 条）。
                content, usage = None, None
                stats = {}
                error = f"transport:{type(exc).__name__}"
            self._merge_stream_stats(stats)
            self._emit_attempt_end(
                attempt=attempt + 1,
                started=attempt_started,
                error=error,
                finish_reason=self.last_finish_reason,
            )
            if not error:
                return content, usage, ""
            if not _retryable(error):
                return None, None, error
            if attempt < self.cfg.max_retries:
                time.sleep(min(2.0 * (attempt + 1), 5.0))

        # 重试用尽。返回 None 而不是抛异常：调用方（感知层 / agent 循环）
        # 的契约是 I4 fail-closed，它需要「判不出来」这个信号。
        return None, None, error

    def _attempt_post(
        self,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
    ) -> tuple[str | None, dict[str, int] | None, str, dict[str, Any]]:
        """非流式的一次尝试：失败折成 ``error`` 码，**不抛**。

        ``error`` 为空串 = 成功。返回的 stats 恒为 ``{}``——非流式没有
        可测的中间读数，账本据此区分「没走流式」与「流式但没测到」。
        """
        try:
            resp = self._ensure_client().post(
                self.cfg.endpoint, json=payload, headers=headers,
            )
        except Exception as exc:
            # 传输层异常：连接失败/超时/DNS/后端进程挂了。重试有意义。
            # 只留异常**类型名**——httpx 的异常串里可能带 URL 里的
            # 查询参数，而 key 有时被塞在 URL 上而不是 header 里。
            return None, None, f"transport:{type(exc).__name__}", {}
        if resp.status_code >= 400:
            error = f"http:{resp.status_code}"
            # 4xx 与 5xx 都不重试，但原因不同：
            #   4xx = 请求本身的问题（401 key 错、404 模型名错、400 参数错），
            #         再发一次结果一样，纯烧时间。
            #   5xx = 后端过载/崩溃，重试有机会成。
            if resp.status_code < 500:
                # ⚠️ **记一次熔断计数**（H-31）。4xx 不重试是对的，
                # 但**「不再发」也要有**——否则 401 期间每一道题
                # 都各发一次（all80：170 次）。
                self.breaker.record_response(resp)
            return None, None, error, {}
        try:
            data = resp.json()
            usage = _usage_of(data)
            content, finish = _content_of(data)
        except _BudgetExhausted as exc:
            # 预算用尽：**换参数就能好**，所以不重试同一请求
            # （重发一次还是同一个预算、还是空）。给的是能照着
            # 做的提示，不是异常类名。
            #
            # ``finish_reason`` 照样记（响应体确实回了 length），
            # 它是「为什么空」的证据，不是一次成功。
            self.last_finish_reason = "length"
            return None, None, f"budget:{exc}", {}
        except (
            ValueError, KeyError, IndexError, TypeError,
            # ``choices[0]`` 不是 Mapping（后端回了 list/str/None）时
            # ``choice.get`` 抛的是它——漏了这个类就等于让畸形响应
            # **击穿** fail-closed：``_exchange`` 不接住，异常一路冒到
            # ``_visit_guarded`` / ``decide`` 的宽 except 里，收成站点
            # unresolved，而不是「这次没判出来」。
            AttributeError,
        ) as exc:
            # 后端回了 200 但内容结构不对。**不重试**：
            # 解析失败几乎总是源于模型稳定输出的某种坏格式，
            # 再问一次它还是那样，重试只是把 30s 超时翻倍。
            return None, None, f"shape:{type(exc).__name__}", {}
        # ⚠️ **成功 ⇒ 连续失败计数清零**（后端恢复了）。
        # 放在解析之后：拿到内容才算「这次成功」。
        self.breaker.record_ok()
        # ⚠️ **成功也可能是「被截断的成功」**（H-41）：
        # ``finish_reason="length"`` 且正文非空 ⇒ 内容在半截
        # 处停了。它**不算失败**（返回行为一字不动），
        # 但必须**进账本**——否则「输出被截断」与「输出完整」
        # 在报表上长得一模一样。
        self.last_finish_reason = finish
        return content, usage, "", {}

    def _attempt_stream(
        self,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        support: StreamSupport,
    ) -> tuple[str | None, dict[str, int] | None, str, dict[str, Any]]:
        """流式的一次尝试：SSE 逐帧累积。失败折成 ``error`` 码，**不抛**。

        三个时钟：connect 10s、段间空闲 ``idle_timeout_s``（httpx read）、
        总墙钟 ``timeout_s``（逐行检查）。⚠️ 总时限拦不住一个正在阻塞的
        read ⇒ 最坏越界一个空闲周期。

        ⚠️ **``reasoning_content`` / ``reasoning`` 读进来就丢**：仓库红线
        不保存 raw CoT；这里的「读」只用于判活性（收到字节 ⇒ 后端在跑）。
        """
        stats: dict[str, Any] = {
            "streamed": True,
            "ttft_ms": None,
            "stream_chunks": 0,
            "max_gap_ms": 0,
            "usage_in_stream": False,
        }
        started = time.perf_counter()
        last_line_at = started
        next_beat = started + PROGRESS_HEARTBEAT_S
        parts: list[str] = []
        chars = 0
        finish = ""
        usage: dict[str, int] | None = None
        saw_done = False
        body = dict(payload)
        body["stream"] = True
        if support.usage:
            # 只有探测确认过才加：不确定就不发，宁可 token 数记 None。
            body["stream_options"] = {"include_usage": True}
        timeout = self._stream_timeout()
        try:
            with self._ensure_client().stream(
                "POST", self.cfg.endpoint, json=body, headers=headers,
                timeout=timeout,
            ) as resp:
                if resp.status_code >= 400:
                    error = f"http:{resp.status_code}"
                    if resp.status_code < 500:
                        self.breaker.record_response(resp)
                    return None, None, error, stats
                if _is_json_response(resp):
                    # 后端/代理忽略了 stream：整份 JSON 照常解析。探测没
                    # 覆盖到的路径（例如网关按请求改写）也不该整批失败。
                    stats["streamed"] = False
                    stats["ttft_ms"] = None
                    try:
                        data = resp.json()
                        usage = _usage_of(data)
                        content, finish = _content_of(data)
                    except _BudgetExhausted as exc:
                        self.last_finish_reason = "length"
                        return None, None, f"budget:{exc}", stats
                    except (
                        ValueError, KeyError, IndexError, TypeError,
                        AttributeError,
                    ) as exc:
                        return None, None, f"shape:{type(exc).__name__}", stats
                    self.breaker.record_ok()
                    self.last_finish_reason = finish
                    return content, usage, "", stats
                for line in resp.iter_lines():
                    now = time.perf_counter()
                    if now - started > self.cfg.timeout_s:
                        return None, None, "transport:total_timeout", stats
                    # 任何一行（含 SSE 注释/心跳帧）都算活性——判的是
                    # 「后端还活着吗」，不是「这一行有没有正文」。
                    if stats["ttft_ms"] is None:
                        stats["ttft_ms"] = int((now - started) * 1000)
                        self._emit("first_byte", ttft_ms=stats["ttft_ms"])
                    gap_ms = int((now - last_line_at) * 1000)
                    last_line_at = now
                    if gap_ms > stats["max_gap_ms"]:
                        stats["max_gap_ms"] = gap_ms
                    if now >= next_beat:
                        next_beat = now + PROGRESS_HEARTBEAT_S
                        self._emit(
                            "heartbeat",
                            elapsed_ms=int((now - started) * 1000),
                            stream_chunks=stats["stream_chunks"],
                            chars=chars,
                            gap_ms=gap_ms,
                        )
                    text = line.strip()
                    if not text or text.startswith(":"):
                        continue          # 注释 / keep-alive
                    if not text.startswith("data:"):
                        continue          # event: / id: 等非数据帧
                    chunk = text[5:].strip()
                    if chunk == "[DONE]":
                        saw_done = True
                        break
                    try:
                        obj = json.loads(chunk)
                    except ValueError:
                        # 分帧/代理问题，**不是**模型输出的问题（模型
                        # 正文里的坏 JSON 由 schema_parse 管）⇒ 可重试。
                        return None, None, "transport:malformed_sse", stats
                    if not isinstance(obj, Mapping):
                        return None, None, "transport:malformed_sse", stats
                    stats["stream_chunks"] += 1
                    if obj.get("usage") is not None:
                        got = _usage_mapping(obj.get("usage"))
                        if got is not None:
                            usage = got
                            stats["usage_in_stream"] = True
                    choices = obj.get("choices")
                    if choices is None:
                        # usage-only 帧（个别 OpenAI 兼容后端省略 choices）
                        # ——已经收过 usage，这一帧没有正文可拼。
                        continue
                    if isinstance(choices, (str, bytes)) or not isinstance(
                        choices, Sequence
                    ):
                        return None, None, "transport:malformed_sse", stats
                    for choice in choices:
                        if not isinstance(choice, Mapping):
                            continue
                        delta = choice.get("delta")
                        if isinstance(delta, Mapping):
                            # ⚠️ 只取 ``delta.content``；``reasoning_content``
                            # / ``reasoning`` **刻意不读**（红线）。
                            piece = delta.get("content")
                            if isinstance(piece, str) and piece:
                                parts.append(piece)
                                chars += len(piece)
                        reason = choice.get("finish_reason")
                        if reason:
                            finish = str(reason)
        except Exception as exc:
            name = type(exc).__name__
            # httpx 的 read（idle）超时单独给一个码：它与总时限同属
            # ``transport:*timeout*`` 分类，但排障时要能分开「多久没
            # 字节」与「总墙钟到了」。
            error = (
                "transport:idle_timeout" if name == "ReadTimeout"
                else f"transport:{name}"
            )
            return None, None, error, stats

        if not saw_done and not finish:
            # 连接被关掉但既没有 ``finish_reason`` 也没有 ``[DONE]``：
            # 可能是代理截断。**绝不把半截当成功**。
            return None, None, "transport:incomplete_stream", stats
        content = "".join(parts)
        if not content.strip():
            if finish == "length":
                exc = _BudgetExhausted(
                    f"max_tokens 用尽（finish_reason=length，content 为空）；"
                    f"调大 {ENV_MAX_TOKENS}"
                )
                self.last_finish_reason = "length"
                return None, None, f"budget:{exc}", stats
            return None, None, "shape:ValueError", stats
        self.breaker.record_ok()
        self.last_finish_reason = finish
        return content, usage, "", stats

    def _merge_stream_stats(self, stats: Mapping[str, Any]) -> None:
        """把一次尝试的读数并进 :attr:`last_stream_stats`。

        ``chat`` 内部可能重试，账本描述的是**整次调用**：帧数求和、
        最大间隔取最大、TTFT 取**第一次拿到的**（重试的「首字」不是这次
        调用多久看到第一个字），``usage_in_stream`` 以最后一次为准。
        """
        if not stats:
            return
        current = self.last_stream_stats
        if not current:
            self.last_stream_stats = dict(stats)
            return
        current["streamed"] = bool(
            current.get("streamed") or stats.get("streamed")
        )
        if current.get("ttft_ms") is None:
            current["ttft_ms"] = stats.get("ttft_ms")
        current["stream_chunks"] = int(current.get("stream_chunks") or 0) + int(
            stats.get("stream_chunks") or 0
        )
        current["max_gap_ms"] = max(
            int(current.get("max_gap_ms") or 0),
            int(stats.get("max_gap_ms") or 0),
        )
        current["usage_in_stream"] = bool(stats.get("usage_in_stream", False))

    def _stream_support(self) -> StreamSupport:
        """本次调用走不走流式（能力探测在**进程内**只做一次）。"""
        if self.cfg.stream is False:
            return StreamSupport(False, False, "off")
        key = (self.cfg.base_url, self.cfg.model)
        with _STREAM_SUPPORT_LOCK:
            cached = _STREAM_SUPPORT.get(key)
            if cached is None:
                if self.breaker.open:
                    return StreamSupport(False, False, "circuit:open")
                cached = probe_stream_support(self.cfg)
                if cached.reason.startswith("quota:"):
                    self.breaker.trip_quota(int(cached.reason.split(":")[1]))
                    return cached
                # 传输层失败不缓存：一刻不可达不等于这个后端不支持流式。
                if not cached.reason.startswith("transport:"):
                    _STREAM_SUPPORT[key] = cached
        if self.cfg.stream is True:
            # 显式 on：不因探测失败而静默降级（那是把配置错误藏起来）。
            # 但 usage 只信探测——不确定就不发 stream_options。
            return StreamSupport(True, cached.usage, "on")
        return cached

    def _stream_timeout(self) -> Any:
        """流式请求的 httpx 超时对象（connect 短、read = 空闲预算）。"""
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - 环境问题
            raise LLMUnavailable("需要 httpx>=0.27") from exc
        return httpx.Timeout(
            connect=min(10.0, self.cfg.idle_timeout_s),
            read=self.cfg.idle_timeout_s,
            write=10.0,
            pool=10.0,
        )

    def _ensure_client(self) -> Any:
        if self._client is None:
            try:
                import httpx
            except ImportError as exc:  # pragma: no cover - 环境问题
                raise LLMUnavailable("需要 httpx>=0.27") from exc
            self._client = httpx.Client(timeout=self.cfg.timeout_s)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


def _content_of(data: Any) -> tuple[str, str]:
    """从 OpenAI 兼容响应里取 ``(content, finish_reason)``。

    刻意**不兜底到 ``choices[0].text`` 或 ``message.reasoning_content``**：
    后者是要被丢掉的 raw CoT（CLAUDE.md 红线），取它等于把思维链
    送进训练数据。

    正文为空时按 ``finish_reason`` 分两类：``"length"`` 说明预算被
    ``max_tokens`` 吃光（推理模型的思考也走这个预算，见
    :data:`DEFAULT_MAX_TOKENS`），抛 :class:`_BudgetExhausted`；
    其余按结构不对处理。

    ⚠️ **``finish_reason`` 要一起返回**，因为「正文非空但被截断」是
    **第三种事实**：请求成功、正文有、但**内容在半截处停了**
    （``finish_reason="length"``）。此前它被当成「干净的成功」⇒
    截断悄悄混进输出，账本上不出来——**只在正文为空时才看
    ``finish_reason``** 这个老口径就是它造成的（见 :attr:`LLMClient.
    last_finish_reason`）。
    """
    choice = data["choices"][0]
    finish = choice.get("finish_reason")
    content = choice["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        if finish == "length":
            raise _BudgetExhausted(
                f"max_tokens 用尽（finish_reason=length，content 为空）；"
                f"调大 {ENV_MAX_TOKENS}"
            )
        raise ValueError("content 为空")
    return content, str(finish or "")


def _usage_mapping(raw: Any) -> dict[str, int] | None:
    """``usage`` 字段 → 两个 token 计数。**取不到就 None，不补零。**

    单拆出来是给流式尾帧用的：vLLM 的最后一帧形如
    ``{"choices": [], "usage": {...}}``，与非流式的 ``data["usage"]``
    是同一份结构，解析口径必须**只有一份**。
    """
    if not isinstance(raw, Mapping):
        return None
    out: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens"):
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        out[key] = value
    return out or None


def _usage_of(data: Any) -> dict[str, int] | None:
    """从响应里取 token 计数。**取不到就 None，不补零。**

    为什么不补 0：账本上「0」与「后端没给」是两个事实。补零后「这一批
    压根没记到 token」会看起来像「这一批一个 token 没花」，于是成本对比
    先错在**分母**上，而这个错不报任何警——它只是让比分看起来很好看。

    只认 ``int``，且**显式排除 ``bool``**（它是 ``int`` 的子类）：字符串
    数字与浮点一律当没给。转换规则一旦开始放宽，各后端各写一种写法，
    账本就变成不可比的——而账本唯一的价值就是可比。

    ``total_tokens`` 刻意不取：它能由两者相加得到，记下来就多一份要与之
    同步的东西（方案 13 §3.6 的账本只声明了两个键）。
    """
    if not isinstance(data, Mapping):
        return None
    return _usage_mapping(data.get("usage"))


def call_ledger_fields(client: Any) -> dict[str, Any]:
    """把客户端的账本读数折成**公共字段**（``llm_calls[]`` 的四个副本共用）。

    为什么共用一份：``llm_calls[]`` 有四个副本（agent 循环 / 感知 /
    writer / 精炼），各自抄一遍字段早晚会漂——同一后端在精炼账里有
    TTFT、在感知账里没有，跨模块就比不了。

    ⚠️ **缺键 = 没测到**，不补 0：

    - ``attempts``：真正打出去的 HTTP 请求数（含客户端内部重试）；
    - ``streamed`` / ``ttft_ms`` / ``max_gap_ms`` / ``stream_chunks`` /
      ``usage_in_stream``：只有走过流式才有（缺键 = 非流式）。

    token 数仍按老口径 ``None``（后端没给），不是 0。
    """
    usage = getattr(client, "last_usage", None) or {}
    fields: dict[str, Any] = {
        "latency_ms": int(getattr(client, "last_latency_ms", 0) or 0),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "error": str(getattr(client, "last_call_error", "") or ""),
    }
    attempts = int(getattr(client, "last_attempts", 0) or 0)
    if attempts > 0:
        fields["attempts"] = attempts
    stats = getattr(client, "last_stream_stats", None) or {}
    if stats.get("streamed"):
        fields["streamed"] = True
        fields["ttft_ms"] = stats.get("ttft_ms")
        fields["max_gap_ms"] = int(stats.get("max_gap_ms") or 0)
        fields["stream_chunks"] = int(stats.get("stream_chunks") or 0)
        fields["usage_in_stream"] = bool(stats.get("usage_in_stream", False))
    return fields


def _is_json_response(resp: Any) -> bool:
    """响应是不是整份 JSON（而不是 SSE）。

    后端或中间代理可能忽略 ``stream: true`` 直接回 JSON——不认这一条
    就会把一整份合法响应当坏 SSE 解析掉，整批落 ``shape:``。
    """
    ctype = str(resp.headers.get("content-type", "")).lower()
    return "application/json" in ctype or "text/json" in ctype


def probe(cfg: LLMConfig, timeout_s: float = 5.0) -> dict[str, Any]:
    """一次性连通性探针——``/models`` 拿模型清单。

    存在的理由与 ``executor`` 下的 ``mcp_probe`` 同源：**上游漂移要能
    立刻看出来**。模型名写错时的症状是每道题都返回 ``None``，
    看起来像「LLM 判不了」，实际是 404。
    """
    try:
        import httpx
    except ImportError as exc:
        raise LLMUnavailable("需要 httpx>=0.27") from exc
    headers = {}
    if cfg.api_key and cfg.api_key != NO_KEY:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    base = cfg.base_url.rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    with httpx.Client(timeout=timeout_s) as c:
        resp = c.get(f"{base}/models", headers=headers)
        resp.raise_for_status()
        return resp.json()


def dump_for_debug(cfg: LLMConfig) -> str:
    """给日志用的配置摘要——**永远不含 key**。"""
    return f"{cfg.model} @ {cfg.base_url} (timeout={cfg.timeout_s}s)"
