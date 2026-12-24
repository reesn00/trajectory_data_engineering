"""批次执行模式。agent 需要 Hermes 运行时，配置错误时禁止回退到 scripted。"""

from __future__ import annotations

import os
from typing import Final, Mapping

EXECUTOR_MODES: Final = ("scripted", "agent")

#: A2a 的私有关口名。A3-1 转正后由 ``--executor-mode`` /
#: ``RunConfig.executor_mode`` 承担，本键降级为参数缺省时的 fallback，
#: 保留到 A3 结束后再撤（老机器上的脚本不会一夜之间改完）。
ENV_EXECUTOR_MODE: Final = "TRAJECTORY_EXECUTOR_MODE"

#: 默认档。**刻意叫它「默认」而不是「兜底」**：没设这个变量时跑
#: scripted 是主动选择，不是「agent 没能开起来」——后者必须报错。
DEFAULT_EXECUTOR_MODE: Final = "scripted"

AGENT: Final = "agent"
SCRIPTED: Final = "scripted"


def configured_mode(env: Mapping[str, str] | None = None) -> str:
    """当前请求的执行器模式。**未知值抛错，不猜。**

    Args:
        env: 注入的环境变量表（测试用）。``None`` = 读 :data:`os.environ`。

    Raises:
        ValueError: 值不在 :data:`EXECUTOR_MODES` 里。空串 = 未设，
            按默认处理——与「设了但打错」是两回事，前者是常态。
    """
    e = os.environ if env is None else env
    raw = (e.get(ENV_EXECUTOR_MODE) or "").strip().lower()
    if not raw:
        return DEFAULT_EXECUTOR_MODE
    if raw not in EXECUTOR_MODES:
        raise ValueError(
            f"未知 {ENV_EXECUTOR_MODE}={raw!r}；可用：{EXECUTOR_MODES}。"
            f"拼错会静默跑成 {DEFAULT_EXECUTOR_MODE} 批，而存档里 "
            f"executor_mode 会诚实写着 {DEFAULT_EXECUTOR_MODE!r}——"
            f"到了 A/B 对比那天，没人分得清那是没灰度还是打错了字。"
        )
    return raw


__all__ = [
    "AGENT",
    "DEFAULT_EXECUTOR_MODE",
    "ENV_EXECUTOR_MODE",
    "EXECUTOR_MODES",
    "SCRIPTED",
    "configured_mode",
]
