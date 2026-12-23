import asyncio
import os
import traceback
from pathlib import Path

from trajectory_pipeline.llm.client import LLMConfig
from trajectory_pipeline.executor.hermes_runtime import HermesRuntime

cfg = LLMConfig.from_env()
rt = HermesRuntime(
    python=Path(os.environ["TRAJECTORY_HERMES_PYTHON"]),
    repository=Path(os.environ["TRAJECTORY_HERMES_REPO"]),
    plugin=Path(os.environ["TRAJECTORY_HERMES_CAMOFOX_PLUGIN"]),
    model=cfg.model,
    allowed_hosts=frozenset({"tv.cctv.com"}),
    workers=1,
)
print("runtime built; model =", cfg.model)


async def main():
    import time
    t0 = time.monotonic()
    try:
        await rt.preflight(aggregator=False)
        print(f"PREFLIGHT OK in {time.monotonic() - t0:.1f}s")
    except BaseException as exc:
        print(f"PREFLIGHT FAILED in {time.monotonic() - t0:.1f}s")
        print("".join(traceback.format_exception(exc)))
        cur = exc.__cause__
        depth = 0
        while cur is not None and depth < 6:
            print(f"\n[cause {depth}] {type(cur).__name__}: {cur}")
            cur = cur.__cause__
            depth += 1


asyncio.run(main())
