"""Independent workflows over an existing batch. No dynamic plugin loading."""
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .config import Identifier, Strict
from .contracts import StageSpec

Text = Annotated[str, Field(min_length=1, max_length=512, pattern=r"\S")]


class Source(Strict):
    source: Identifier


class Mutation(Source):
    apply: bool = False
    reason: Text


class Sheet(Source):
    worksheet: Identifier | None = None


class ApplyReview(Mutation):
    worksheet: Identifier


class Downgrade(Mutation):
    urls: list[Text] = Field(min_length=1)
    branches: list[Identifier] | None = None


class Relabel(Mutation):
    urls: list[Text] = Field(min_length=1)
    to_branch: Identifier


class Drop(Mutation):
    task_id: Identifier | None = None
    branch: Identifier | None = None
    urls: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def targeted(self):
        if not (self.task_id or self.branch or self.urls):
            raise ValueError("必须指定撤池范围")
        return self


class Purge(Mutation):
    run_id: Annotated[str, Field(pattern="^[a-zA-Z0-9_-]{1,64}$")]


class Regen(Mutation):
    only_old: bool = True
    max_calls: int = Field(default=100, ge=1)


class Compare(Source):
    other: Identifier


class Replay(Source):
    perceptor: Literal["rule", "llm", "both"] = "rule"


class Probe(Source):
    driver: Literal["camofox", "obscura"] = "camofox"
    limit: int = Field(default=1, ge=1, le=100)
    timeout_s: float = Field(default=30, gt=0, le=600)
    title: Text
    task_id: Identifier


class Trajectory(Source):
    format: Literal["records", "views", "native"] = "records"
    onsite: bool = False


def spec(plugin, stage, schema, effect="CREATE"):
    return StageSpec(plugin, stage, schema, effect=effect, resume_policy="RECONCILE",
                     handler="trajectory_pipeline.orchestration.maintenance:execute")


GUARD = "guardrail_flow"
SYNTH = "trajectory_synthesis"
SPECS = (
    spec(GUARD, "review_export", Source),
    spec(GUARD, "review_prefill", Sheet),
    spec(GUARD, "review_settle", Sheet),
    *(spec(GUARD, name, schema, "MUTATE") for name, schema in (
        ("review_apply", ApplyReview), ("downgrade", Downgrade), ("relabel", Relabel),
        ("sync_labels", Mutation), ("pool_add", Mutation), ("pool_drop", Drop),
        ("purge_run", Purge))),
    spec(SYNTH, "rationale_regen", Regen, "MUTATE"),
    spec(SYNTH, "failclosed", Source),
    spec("validation", "perception_replay", Replay, "READ_ONLY"),
    spec("validation", "compare_drivers", Compare, "READ_ONLY"),
    spec("validation", "trajectory_contract", Trajectory, "READ_ONLY"),
    *(spec("task_execution", name, Probe) for name in
      ("probe", "proberun", "staticprobe", "mediaprobe", "mediabrowse")),
)
NAMES = {s.stage for s in SPECS}


def check(steps):
    if len({s.params["source"] for s in steps}) != 1:
        raise ValueError("独立操作必须绑定同一来源批次")
    previous = set()
    if "review_export" in {s.spec.stage for s in steps} and steps[0].spec.stage != "review_export":
        raise ValueError("复核导出必须位于工作稿操作之前")
    for step in steps:
        name = step.spec.stage
        if name not in NAMES:
            raise ValueError("独立操作不可混入采集交付计划")
        if name == "review_prefill" and "review_settle" in previous:
            raise ValueError("复核预填必须早于裁定收敛")
        if step.params.get("worksheet") and previous & {"review_export", "review_prefill"}:
            raise ValueError("不可在同一工作稿链中覆盖上一步结果")
        if name in ("review_prefill", "review_settle") and not (
                step.params["worksheet"] or previous & {"review_export", "review_prefill"}):
            raise ValueError("缺少复核工作稿")
        previous.add(name)
    if len(steps) > 1 and not (
            all(s.spec.effect == "MUTATE" for s in steps)
            or previous <= {"review_export", "review_prefill", "review_settle"}
            or all(s.spec.effect == "READ_ONLY" for s in steps)):
        raise ValueError("请分别执行治理、导出、诊断与派生流程")
