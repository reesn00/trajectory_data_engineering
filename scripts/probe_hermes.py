import hashlib
import os
import subprocess
from pathlib import Path

from trajectory_pipeline.llm.client import LLMConfig
from trajectory_pipeline.executor.hermes_runtime import (
    HERMES_REVISION, PLUGIN_SHA256, HermesRuntime,
)

print("env HERMES_PYTHON   =", os.environ.get("TRAJECTORY_HERMES_PYTHON"))
print("env HERMES_REPO     =", os.environ.get("TRAJECTORY_HERMES_REPO"))
print("env HERMES_PLUGIN   =", os.environ.get("TRAJECTORY_HERMES_CAMOFOX_PLUGIN"))
print("env LLM_MODEL       =", os.environ.get("TRAJECTORY_LLM_MODEL"))

cfg = LLMConfig.from_env()
print("resolved model      =", repr(cfg.model))
print("model has semicolon =", ";" in (cfg.model or ""))

repo = Path(os.environ["TRAJECTORY_HERMES_REPO"])
plugin = Path(os.environ["TRAJECTORY_HERMES_CAMOFOX_PLUGIN"])
run_py = repo / "run_agent.py"
print("run_agent.py exists =", run_py.is_file())
print("plugin.yaml exists  =", (plugin / "plugin.yaml").is_file())

rev = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                     capture_output=True, text=True).stdout.strip()
print("git HEAD match      =", rev == HERMES_REVISION, rev[:12])

d = hashlib.sha256()
for p in sorted([*plugin.glob("*.py"), plugin / "plugin.yaml"]):
    d.update(p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
print("plugin sha match    =", d.hexdigest() == PLUGIN_SHA256)
print("  actual =", d.hexdigest())
print("  pinned =", PLUGIN_SHA256)

try:
    HermesRuntime(python=Path(os.environ["TRAJECTORY_HERMES_PYTHON"]), repository=repo,
                  plugin=plugin, model=cfg.model,
                  allowed_hosts=frozenset({"tv.cctv.com"}), workers=1)
    print("CONSTRUCT: OK")
except Exception as exc:
    print("CONSTRUCT FAILED:", type(exc).__name__, exc)
