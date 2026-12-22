"""Closed schemas for versioned datasets and their feedback loop."""
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .config import Identifier
from .contracts import StageSpec
from .maintenance_specs import Source

Version = Annotated[int, Field(gt=0)]
Scope = Literal["site", "trajectory"]


class Workspace(Source):
    data_batch: Identifier | None = None


class Frozen(Workspace):
    version: Version


class Compare(Frozen):
    baseline: Version

    @model_validator(mode="after")
    def ordered(self):
        if self.baseline >= self.version:
            raise ValueError("需要更早的基线")
        return self


class Write(Workspace):
    apply: bool = False


class Annotate(Write):
    dimensions_only: bool = False


class Freeze(Write):
    version: Version
    from_version: int = Field(default=0, ge=0)
    regression: int = Field(default=0, ge=0)
    refresh_scores: bool = False
    refresh_gold: bool = False
    refresh_label: bool = False
    refresh_code: bool = False
    refresh_surface: bool = False
    backfill_labeled_sites: bool = False

    @model_validator(mode="after")
    def refresh(self):
        if self.version <= self.from_version or (not self.from_version and any(
                v for k, v in self.model_dump().items() if k.startswith(("refresh_", "backfill_")))):
            raise ValueError("刷新需要指定上一冻结版")
        return self


class RubricCheck(Workspace):
    verify_cards: bool = False


class Agreement(Frozen):
    emit_disagreements: bool = False


class Import(Write):
    version: Version


class Reflow(Frozen):
    scope: Scope = "trajectory"


class Apply(Reflow):
    apply: bool = False


class Judge(Frozen):
    limit: int = Field(default=1, ge=1, le=100)


class Trajectories(Workspace):
    format: Literal["records", "views", "native"] = "records"
    use_judge: bool = False


class Init(Reflow):
    owner: Identifier
    apply: bool = False


class Upload(Init):
    project_id: Version


class Export(Reflow):
    project_id: Version


class Bridge(Write):
    owner: Identifier
    project_id: Version
    limit: int = Field(default=1, ge=1, le=100)


class ScoutUpload(Bridge):
    purpose: Literal["manual_review", "release_delivery"] | None = None


def stages(plugin, schemas, effect="CREATE"):
    for stage, schema in schemas.items():
        yield StageSpec(plugin, stage, schema, effect=effect, resume_policy="RECONCILE",
                        handler="trajectory_pipeline.orchestration.golden:execute")


DATA = "golden_dataset"
FEEDBACK = "golden_feedback"
SPECS = (
    *stages(DATA, dict(from_scout=Workspace, overlay_scout=Workspace, agreement=Agreement)),
    *stages(DATA, dict(annotate=Annotate, freeze=Freeze), "MUTATE"),
    *stages(DATA, dict(ls_init_project=Init, ls_upload=Upload), "EXTERNAL_WRITE"),
    *stages(FEEDBACK, dict(ls_export_annotations=Export, reflow_worksheet=Reflow,
                           worklist_build=Frozen, worklist_status=Frozen, goldwork_worksheet=Frozen,
                           goldwork_status=Frozen, triage_check=Frozen,
                           rubric_changelog_check=RubricCheck, rubric_changelog_audit=Compare)),
    *stages(FEEDBACK, dict(reflow_apply=Apply, triage_import=Import), "MUTATE"),
    *stages("evaluation", dict(trajectory_eval=Trajectories, batch_asserts=Frozen, snapshot=Frozen,
                               disagreement=Frozen, d10_readout=Frozen, d10_judge=Judge,
                               triggers=Frozen, sampling=Frozen, judge_pairs=Frozen)),
    *stages("evaluation", dict(ls_upload=ScoutUpload, ls_refresh=Bridge), "EXTERNAL_WRITE"),
    *stages("validation", dict(calibration_verify=Compare, calibration_gate=Compare,
                               golden_provenance=Frozen, golden_consistency=Workspace, golden_diff=Compare)),
)
KEYS = {(s.plugin, s.stage) for s in SPECS}


def remote(step):
    return (step.spec.effect == "EXTERNAL_WRITE"
            or step.spec.stage in ("ls_export_annotations", "d10_judge")
            or (step.spec.stage == "trajectory_eval" and step.params.get("use_judge", False)))


def check(steps):
    if any((s.spec.plugin, s.spec.stage) not in KEYS for s in steps):
        raise ValueError("黄金集操作需要独立计划")
    if len({(s.params["source"], s.params["data_batch"]) for s in steps}) != 1:
        raise ValueError("同一计划必须绑定同一输入")
    if len(steps) > 1 and any(remote(s) or s.spec.effect == "MUTATE" for s in steps):
        raise ValueError("写入及外部调用必须单独授权")
