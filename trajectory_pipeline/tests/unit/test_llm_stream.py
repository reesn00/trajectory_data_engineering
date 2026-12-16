"""``llm/client.py`` 的**流式传输**——SSE 解析、三个时钟、能力探测。

这一组盯三件事：

1. **契约不变**：流式与非流式都返回 ``(content, usage, error)``，
   失败仍是返回值、不是异常；
2. **红线**：``reasoning_content`` 读进来就丢，绝不进正文；
3. **可判定**：空闲超时 / 总时限 / 半截流各有各的码，账本上的
   ``ttft_ms`` / ``max_gap_ms`` 能把「慢」与「卡」分开。
"""

from __future__ import annotations

import json

import pytest

from trajectory_pipeline.llm import client as client_module
from trajectory_pipeline.llm.client import (
    LLMClient,
    LLMConfig,
    LLMUnavailable,
    StreamSupport,
    probe_stream_support,
)


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    """不让门禁白等重试退避（退避时长本身不是这里要断言的东西）。"""
    monkeypatch.setattr(client_module.time, "sleep", lambda _s: None)
    # 能力缓存是**进程级**的：不清就把上一条用例的结论贴到下一条上。
    client_module._STREAM_SUPPORT.clear()
    yield
    client_module._STREAM_SUPPORT.clear()


class _StreamResp:
    """流式响应替身：按行回放；元素是异常时在那一行抛出。"""

    def __init__(
        self,
        lines,
        *,
        status: int = 200,
        headers: dict | None = None,
        json_body=None,
    ) -> None:
        self._lines = list(lines)
        self.status_code = status
        self.headers = headers or {"content-type": "text/event-stream"}
        self._json = json_body
        self.closed = False

    def iter_lines(self):
        for line in self._lines:
            if isinstance(line, BaseException):
                raise line
            yield line

    def json(self):
        return self._json

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False


class _StreamTransport:
    """``stream()`` 替身。每次调用取一个响应；``post`` 不允许出现。"""

    def __init__(self, *resps: _StreamResp) -> None:
        self._resps = list(resps)
        self.sent: list[dict] = []
        self.streams = 0
        self.posts = 0

    def stream(self, method, url, *, json, headers, timeout):
        self.sent.append(json)
        self.streams += 1
        return self._resps.pop(0)

    def post(self, url, *, json, headers):
        self.posts += 1
        raise AssertionError("流式路径不该走 post")


class _PostTransport:
    """非流式替身（``stream=off`` 的回归守卫用）。"""

    def __init__(self, payload) -> None:
        self.payload = payload
        self.sent: list[dict] = []

    def post(self, url, *, json, headers):
        self.sent.append(json)
        payload = self.payload

        class _R:
            status_code = 200

            def json(self):
                return payload

        return _R()


def _chunk(content=None, finish=None, *, reasoning=None, usage=None) -> dict:
    delta: dict = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    obj: dict = {"choices": [{"delta": delta, "finish_reason": finish}]}
    if usage is not None:
        obj["usage"] = usage
    return obj


def _sse(*chunks: dict, done: bool = True) -> list[str]:
    lines: list[str] = []
    for obj in chunks:
        lines.append("data: " + json.dumps(obj, ensure_ascii=False))
        lines.append("")
    if done:
        lines.append("data: [DONE]")
    return lines


def _stream_client(resp, *, stream=True, **cfg) -> tuple[LLMClient, _StreamTransport]:
    """造一个走流式的真客户端 + 传输替身。探测被替身接管。"""
    cfg.setdefault("base_url", "http://x")
    cfg.setdefault("model", "m")
    cfg.setdefault("max_retries", 0)
    c = LLMClient(LLMConfig(stream=stream, **cfg))
    t = _StreamTransport(resp)
    c._client = t
    return c, t


@pytest.fixture(autouse=True)
def _probe_ok(monkeypatch):
    """默认探测结论：支持流式且流里有 usage。单条用例可覆盖。"""
    monkeypatch.setattr(
        client_module, "probe_stream_support",
        lambda cfg, **kw: StreamSupport(True, True, ""),
    )


class TestSSE解析:
    def test_正文逐帧拼起来(self):
        c, t = _stream_client(_StreamResp(_sse(
            _chunk("你"), _chunk("好"), _chunk(finish="stop"),
        )))
        assert c.chat("s", "u") == "你好"
        assert t.sent[0]["stream"] is True
        assert t.sent[0]["stream_options"] == {"include_usage": True}
        assert c.last_finish_reason == "stop"

    def test_reasoning帧不进正文(self):
        """仓库红线：raw CoT 不保存。思考帧只算活性，一个字节都不留。"""
        c, _ = _stream_client(_StreamResp(_sse(
            _chunk(reasoning="我先看看页面……"),
            _chunk("结"), _chunk("论"), _chunk(finish="stop"),
        )))
        assert c.chat("s", "u") == "结论"

    def test_usage只在尾帧也能取到(self):
        """vLLM 的最后一帧形如 ``{"choices": [], "usage": {...}}``。"""
        c, _ = _stream_client(_StreamResp(_sse(
            _chunk("好"), _chunk(finish="stop"),
            {"choices": [], "usage": {"prompt_tokens": 12,
                                      "completion_tokens": 3}},
        )))
        assert c.chat("s", "u") == "好"
        assert c.last_usage == {"prompt_tokens": 12, "completion_tokens": 3}
        assert c.last_stream_stats["usage_in_stream"] is True

    def test_usage帧省略choices也不炸(self):
        """个别后端省掉 ``choices``；usage-only 帧不该被当成坏帧。"""
        c, _ = _stream_client(_StreamResp(_sse(
            _chunk("好"),
            {"usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        )))
        assert c.chat("s", "u") == "好"
        assert c.last_usage == {"prompt_tokens": 1, "completion_tokens": 1}

    def test_没要usage时记账是None不是0(self):
        c = LLMClient(LLMConfig(
            base_url="http://x", model="m", stream=True, max_retries=0,
        ))
        c._client = _StreamTransport(_StreamResp(_sse(
            _chunk("好"), _chunk(finish="stop"),
        )))
        assert c.chat("s", "u") == "好"
        assert c.last_usage is None
        assert c.last_stream_stats["usage_in_stream"] is False

    def test_注释帧与心跳帧只算活性(self):
        c, _ = _stream_client(_StreamResp([
            ": ping", "", "event: message", "data: " + json.dumps(_chunk("好")),
            "data: " + json.dumps(_chunk(finish="stop")), "data: [DONE]",
        ]))
        assert c.chat("s", "u") == "好"
        assert c.last_stream_stats["ttft_ms"] is not None

    def test_后端忽略stream回JSON也能解析(self):
        """探测没覆盖到的代理改写不该让整批落 ``shape:``。"""
        c, _ = _stream_client(_StreamResp(
            [], headers={"content-type": "application/json; charset=utf-8"},
            json_body={"choices": [{"message": {"content": "好"},
                                    "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
        ))
        assert c.chat("s", "u") == "好"
        assert c.last_stream_stats["streamed"] is False

    def test_空正文加length走预算错误(self):
        c, _ = _stream_client(_StreamResp(_sse(_chunk(finish="length"))))
        assert c.chat("s", "u") is None
        assert c.last_call_error.startswith("budget:")
        assert "TRAJECTORY_LLM_MAX_TOKENS" in c.last_call_error
        assert c.last_finish_reason == "length"

    def test_空正文非length走shape(self):
        c, _ = _stream_client(_StreamResp(_sse(_chunk(finish="stop"))))
        assert c.chat("s", "u") is None
        assert c.last_call_error == "shape:ValueError"


class Test流式失败面:
    def test_坏帧可重试(self):
        """分帧坏了是传输问题（不是模型输出问题）⇒ 重试有意义。"""
        bad = _StreamResp(["data: {不是 json"])
        good = _StreamResp(_sse(_chunk("好"), _chunk(finish="stop")))
        c = LLMClient(LLMConfig(
            base_url="http://x", model="m", stream=True, max_retries=1,
        ))
        t = _StreamTransport(bad, good)
        c._client = t
        assert c.chat("s", "u") == "好"
        assert t.streams == 2
        assert c.last_call_error == ""

    def test_半截流绝不返回半截内容(self):
        """连接干净地关掉、但没有 finish_reason 也没有 [DONE] ⇒ 失败。"""
        c, _ = _stream_client(_StreamResp([
            "data: " + json.dumps(_chunk("半截")),
        ]))
        assert c.chat("s", "u") is None
        assert c.last_call_error == "transport:incomplete_stream"

    def test_空闲超时单独有码(self):
        class ReadTimeout(Exception):
            pass

        c, _ = _stream_client(_StreamResp([ReadTimeout("stuck")]))
        assert c.chat("s", "u") is None
        assert c.last_call_error == "transport:idle_timeout"

    def test_总时限到了就收口(self):
        """流式下 timeout_s 是**总墙钟**：每秒吐一个 token 不能永远跑。"""
        c, _ = _stream_client(
            _StreamResp(_sse(_chunk("好"), _chunk(finish="stop"))),
            timeout_s=1e-9,
        )
        assert c.chat("s", "u") is None
        assert c.last_call_error == "transport:total_timeout"

    def test_4xx不重试且计入熔断(self):
        c = LLMClient(LLMConfig(
            base_url="http://x", model="m", stream=True, max_retries=2,
        ))
        t = _StreamTransport(_StreamResp([], status=401))
        c._client = t
        assert c.chat("s", "u") is None
        assert c.last_call_error == "http:401"
        assert t.streams == 1
        assert c.breaker.consecutive_4xx == 1


class Test能力探测与开关:
    def test_off一个stream字段都不发(self):
        c = LLMClient(LLMConfig(base_url="http://x", model="m", stream=False))
        t = _PostTransport({"choices": [{"message": {"content": "好"},
                                         "finish_reason": "stop"}]})
        c._client = t
        assert c.chat("s", "u") == "好"
        assert "stream" not in t.sent[0]
        assert c.last_stream_stats == {}

    def test_auto探测一次就缓存(self, monkeypatch):
        calls = []

        def _probe(cfg, **kw):
            calls.append(cfg.model)
            return StreamSupport(True, True, "")

        monkeypatch.setattr(client_module, "probe_stream_support", _probe)
        cfg = LLMConfig(base_url="http://x", model="m", stream=None)
        for _ in range(2):
            c = LLMClient(cfg)
            c._client = _StreamTransport(_StreamResp(_sse(
                _chunk("好"), _chunk(finish="stop"),
            )))
            assert c.chat("s", "u") == "好"
        assert calls == ["m"], "能力是部署属性——一批里每题探一次是浪费"

    def test_auto探测不支持就走非流式(self, monkeypatch):
        monkeypatch.setattr(
            client_module, "probe_stream_support",
            lambda cfg, **kw: StreamSupport(False, False, "http:400"),
        )
        c = LLMClient(LLMConfig(base_url="http://x", model="m", stream=None))
        t = _PostTransport({"choices": [{"message": {"content": "好"},
                                         "finish_reason": "stop"}]})
        c._client = t
        assert c.chat("s", "u") == "好"
        assert "stream" not in t.sent[0]

    def test_传输层探测失败不缓存(self, monkeypatch):
        """一刻不可达不等于这个后端不支持流式——缓存住就是一次抖动
        把整批的能力永久降级。"""
        calls = []

        def _probe(cfg, **kw):
            calls.append(1)
            return StreamSupport(False, False, "transport:ConnectError")

        monkeypatch.setattr(client_module, "probe_stream_support", _probe)
        cfg = LLMConfig(base_url="http://x", model="m", stream=None)
        for _ in range(2):
            c = LLMClient(cfg)
            c._client = _PostTransport({"choices": [{
                "message": {"content": "好"}, "finish_reason": "stop",
            }]})
            c.chat("s", "u")
        assert len(calls) == 2

    def test_on不因探测失败而静默降级(self, monkeypatch):
        """显式 on = 操作员断言过能力；静默降级等于把配置错误藏起来。"""
        monkeypatch.setattr(
            client_module, "probe_stream_support",
            lambda cfg, **kw: StreamSupport(False, False, "http:400"),
        )
        c, t = _stream_client(_StreamResp(_sse(
            _chunk("好"), _chunk(finish="stop"),
        )), stream=True)
        # 探测说没 usage ⇒ 不带 stream_options，但不改走非流式。
        assert c.chat("s", "u") == "好"
        assert t.posts == 0
        assert "stream_options" not in t.sent[0]


class Test探测实现:
    """``probe_stream_support`` 本身——它不走熔断、不重试、不记账。"""

    class _FakeClient:
        def __init__(self, responses):
            self._responses = list(responses)
            self.sent: list[dict] = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, *, json, headers):
            self.sent.append(json)
            return self._responses.pop(0)

    class _FakeResp:
        def __init__(self, status, text="", content_type="text/event-stream"):
            self.status_code = status
            self.text = text
            self.headers = {"content-type": content_type}

    def _run(self, monkeypatch, responses) -> client_module.StreamSupport:
        import httpx

        fake = self._FakeClient(responses)
        monkeypatch.setattr(httpx, "Client", lambda **kw: fake)
        cfg = LLMConfig(base_url="http://x", model="m")
        # 用模块导入时拿到的真函数：autouse 夹具把模块属性换成了替身，
        # 这里要测的是**实现本身**。
        return probe_stream_support(cfg)

    def test_SSE且带usage(self, monkeypatch):
        text = "\n".join([
            "data: " + json.dumps(_chunk("x")),
            "data: " + json.dumps({"choices": [], "usage": {
                "prompt_tokens": 1, "completion_tokens": 1}}),
            "data: [DONE]",
        ])
        support = self._run(monkeypatch, [self._FakeResp(200, text)])
        assert support.supported is True and support.usage is True

    def test_不认stream_options就去掉再探(self, monkeypatch):
        text = "data: " + json.dumps(_chunk("x")) + "\ndata: [DONE]"
        support = self._run(monkeypatch, [
            self._FakeResp(400),
            self._FakeResp(200, text),
        ])
        assert support.supported is True
        assert support.usage is False, "没探到 usage 就不许赌"

    def test_忽略stream回JSON按不支持处理(self, monkeypatch):
        support = self._run(monkeypatch, [
            self._FakeResp(200, "{}", content_type="application/json"),
        ])
        assert support.supported is False and support.reason == "json_only"

    def test_连不上只报这一次(self, monkeypatch):
        import httpx

        class _Boom:
            def __init__(self, **kw): pass
            def __enter__(self): return self
            def __exit__(self, *exc): return False
            def post(self, *a, **kw):
                raise httpx.ConnectError("no route")

        monkeypatch.setattr(httpx, "Client", _Boom)
        support = probe_stream_support(
            LLMConfig(base_url="http://x", model="m"),
        )
        assert support.supported is False
        assert support.reason == "transport:ConnectError"


class Test配置面:
    @pytest.mark.parametrize(
        "raw,expected",
        [("", False), ("off", False), ("0", False), ("false", False),
         ("auto", None), ("on", True), ("1", True), ("true", True)],
    )
    def test_stream取值(self, raw, expected):
        env = {"TRAJECTORY_LLM_BASE_URL": "http://x", "TRAJECTORY_LLM_MODEL": "m"}
        if raw:
            env["TRAJECTORY_LLM_STREAM"] = raw
        assert LLMConfig.from_env(env).stream is expected

    def test_非法取值报错不猜(self):
        with pytest.raises(LLMUnavailable, match="TRAJECTORY_LLM_STREAM"):
            LLMConfig.from_env({
                "TRAJECTORY_LLM_BASE_URL": "http://x",
                "TRAJECTORY_LLM_MODEL": "m",
                "TRAJECTORY_LLM_STREAM": "maybe",
            })

    def test_idle缺省跟着总时限收口(self):
        cfg = LLMConfig.from_env({
            "TRAJECTORY_LLM_BASE_URL": "http://x",
            "TRAJECTORY_LLM_MODEL": "m",
            "TRAJECTORY_LLM_TIMEOUT_S": "30",
        })
        assert cfg.idle_timeout_s == 30.0

    def test_idle缺省值盖得住实测首字时间(self):
        """实测（2026-12-03 E029 旁挂）单次调用 p50 71.5s / p90 147.7s
        ⇒ 缺省 120 会把 ~12% 的健康慢调用误判成卡死。缺省必须 ≥ p90。"""
        cfg = LLMConfig.from_env({
            "TRAJECTORY_LLM_BASE_URL": "http://x",
            "TRAJECTORY_LLM_MODEL": "m",
        })
        assert cfg.idle_timeout_s == client_module.DEFAULT_IDLE_TIMEOUT_S
        assert cfg.idle_timeout_s >= 300.0

    def test_idle显式大于总时限报错(self):
        with pytest.raises(LLMUnavailable, match="TRAJECTORY_LLM_IDLE_TIMEOUT_S"):
            LLMConfig.from_env({
                "TRAJECTORY_LLM_BASE_URL": "http://x",
                "TRAJECTORY_LLM_MODEL": "m",
                "TRAJECTORY_LLM_TIMEOUT_S": "60",
                "TRAJECTORY_LLM_IDLE_TIMEOUT_S": "120",
            })

    def test_升配继承流式开关与空闲预算(self):
        base = LLMConfig(
            base_url="http://x", model="m", stream=None, idle_timeout_s=90.0,
        )
        esc = LLMConfig.escalate_from_env(
            base=base,
            env={
                "TRAJECTORY_LLM_ESCALATE_BASE_URL": "http://y",
                "TRAJECTORY_LLM_ESCALATE_MODEL": "big",
            },
        )
        assert esc.stream is None and esc.idle_timeout_s == 90.0


class Test流式读数:
    def test_stats有ttft与chunks(self):
        c, _ = _stream_client(_StreamResp(_sse(
            _chunk("你"), _chunk("好"), _chunk(finish="stop"),
        )))
        assert c.chat("s", "u") == "你好"
        stats = c.last_stream_stats
        assert stats["streamed"] is True
        assert isinstance(stats["ttft_ms"], int) and stats["ttft_ms"] >= 0
        assert stats["stream_chunks"] == 3, "每个 data 帧算一个（[DONE] 不算）"
        assert stats["max_gap_ms"] >= 0

    def test_进度事件含首字节与心跳(self, monkeypatch):
        monkeypatch.setattr(client_module, "PROGRESS_HEARTBEAT_S", 0.0)
        seen: list = []
        c, _ = _stream_client(_StreamResp(_sse(
            _chunk("好"), _chunk(finish="stop"),
        )))
        c.progress = seen.append
        assert c.chat("s", "u") == "好"
        names = [e["event"] for e in seen]
        assert names[0] == "call_start" and seen[0]["stream"] is True
        assert "first_byte" in names and "heartbeat" in names
        assert names[-1] == "attempt_end"
        end = seen[-1]
        assert end["ok"] is True and end["stream"] is True
        assert end["stream_chunks"] == 2
