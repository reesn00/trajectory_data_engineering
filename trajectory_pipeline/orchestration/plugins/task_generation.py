import json

from trajectory_pipeline.executor.archive import scan_credentials
from trajectory_pipeline.common.atomic import write_json_atomic
from trajectory_pipeline.taskgen.persona.library import load_library
from trajectory_pipeline.taskgen.sampler import sample_tasks

from ..contracts import StageContext, StageResult


def sample(ctx: StageContext) -> StageResult:
    path = ctx.root / ctx.params["out"]
    if path.exists() or path.is_symlink():
        return StageResult("error")
    batch = sample_tasks(ctx.params["n"], seed=ctx.params["seed"], library=load_library())
    payload = batch.to_json(batch_id=ctx.batch_id)
    if scan_credentials(json.dumps(payload, ensure_ascii=False)):
        return StageResult("error")
    write_json_atomic(path, payload)
    return StageResult("passed", {"plan": (path,)}, metrics={
        "total": batch.report.requested, "written": batch.report.produced,
    })
