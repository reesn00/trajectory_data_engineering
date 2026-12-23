import json

from trajectory_pipeline.executor.archive import scan_credentials
from trajectory_pipeline.common.atomic import write_json_atomic
from trajectory_pipeline.taskgen.persona.library import load_library
from trajectory_pipeline.taskgen.sampler import sample_tasks

from ..contracts import StageContext, StageResult


def _target_prompt(item, query, login):
    item["provenance"]["original_prompt"] = item["prompt_text"]
    if query:
        item["provenance"]["original_query"] = item["search_query"]
        item["search_query"] = query
    if login:
        item["prompt_text"] += (
            "。请核实播放器是否明确要求登录才能观看。不要登录、注册或购买。"
            "请区分登录入口、会员付费、试看和观看前必须登录。若证据不足，明确说明无法确认，不推断其他平台。"
        )
    else:
        item["prompt_text"] = (
            f"请从视频网站的频道或搜索入口开始，使用站内搜索框输入《{item['title']}》的片名并提交。"
            "请根据搜索结果查找正片，说明实际验证的范围。不要登录或付费。"
            + item["prompt_text"]
        )


def sample(ctx: StageContext) -> StageResult:
    path = ctx.root / ctx.params["out"]
    if path.exists() or path.is_symlink():
        return StageResult("error")
    batch = sample_tasks(ctx.params["n"], seed=ctx.params["seed"], library=load_library())
    payload = batch.to_json(batch_id=ctx.batch_id)
    query = ctx.params.get("entry_query")
    login = ctx.params.get("login_check")
    if query is not None or login:
        if len(payload["instances"]) != 1 or (query is not None and not query.strip()):
            return StageResult("error")
        _target_prompt(payload["instances"][0], query, login)
    if scan_credentials(json.dumps(payload, ensure_ascii=False)):
        return StageResult("error")
    write_json_atomic(path, payload)
    return StageResult("passed", {"plan": (path,)}, metrics={
        "total": batch.report.requested, "written": batch.report.produced,
    })
