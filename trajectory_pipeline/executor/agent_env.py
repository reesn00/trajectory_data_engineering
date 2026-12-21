"""Agent 执行前的宿主环境快照与 system prompt 环境块。

一次 run 执行前采集一次（运行系统 / 平台 / 宿主终端 / 时间），注入 system
prompt，随 P1 存档落盘；同一次 run 内所有 agent_loop 调用复用同一份快照，
保证执行与轨迹逐字一致。
"""

from __future__ import annotations

import os
import platform
import sys
from datetime import datetime, timezone
from typing import Mapping


def detect_host_shell(environ: Mapping[str, str] | None = None) -> str:
    """宿主 shell 名（bash / PowerShell 等）。对浏览器 agent 不可操作。"""
    env = os.environ if environ is None else environ
    shell = str(env.get("SHELL") or "").strip()
    if shell:
        return shell.replace("\\", "/").rsplit("/", 1)[-1]
    if sys.platform.startswith("win"):
        if env.get("PSModulePath"):
            return "PowerShell"
        comspec = str(env.get("COMSPEC") or "").strip()
        return comspec.replace("\\", "/").rsplit("/", 1)[-1] if comspec else "PowerShell"
    return "bash"


def collect_runtime_env(now: datetime | None = None) -> dict[str, str]:
    """采集宿主环境快照。``now`` 传入时用于测试固定时间。"""
    moment = datetime.now(timezone.utc) if now is None else now
    return {
        "system": f"{platform.system()} {platform.release()}".strip(),
        "platform": f"{sys.platform} ({platform.machine()})",
        "shell": detect_host_shell(),
        "time": moment.isoformat(timespec="seconds"),
    }


def render_env_block(env: Mapping[str, str]) -> str:
    """渲染成确定性文本块（同一 env 输出逐字相同）。"""
    return (
        "运行环境：\n"
        f"- 系统：{env.get('system', '')}\n"
        f"- 平台：{env.get('platform', '')}\n"
        f"- 终端：{env.get('shell', '')}\n"
        f"- 时间：{env.get('time', '')}\n"
    )


__all__ = ["collect_runtime_env", "detect_host_shell", "render_env_block"]
