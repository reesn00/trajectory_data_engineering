"""执行端的宿主环境快照接口。"""

from trajectory_pipeline.common.runtime_env import collect_runtime_env, detect_host_shell, render_env_block

__all__ = ["collect_runtime_env", "detect_host_shell", "render_env_block"]
