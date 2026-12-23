"""Static declarations. Only code can register a handler or change a gate."""
from typing import Literal

from pydantic import Field, PositiveInt

from .config import Profile, Strict
from .contracts import StageSpec
from .golden_specs import SPECS as GOLDEN
from .maintenance_specs import SPECS as MAINTENANCE

PLUGINS = ("task_generation", "task_execution", "guardrail_flow", "trajectory_synthesis",
           "validation", "evaluation", "golden_dataset", "golden_feedback")


class Sample(Strict):
    n: PositiveInt
    seed: int
    entry_query: str | None = Field(default=None, min_length=1, max_length=120)
    login_check: bool = False
    out: str = "${run.root}/plan.json"


class Budget(Strict):
    max_candidates: PositiveInt
    agent_max_steps: PositiveInt
    per_site_timeout_s: float = Field(gt=0, allow_inf_nan=False)
    hermes_wait_s: float = Field(default=180, ge=0, allow_inf_nan=False)
    season_search_limit: int = Field(default=5, ge=0, strict=True)


class Model(Strict):
    llm_profile: Profile


class HermesPrices(Strict):
    input: float = Field(ge=0, allow_inf_nan=False)
    output: float = Field(ge=0, allow_inf_nan=False)


class Execution(Model):
    workers: int = Field(default=1, ge=1, le=4)
    engine: Literal["baidu", "bing", "duckduckgo"] | None = None
    llm_profile: Literal["default", "agent"]
    executor_mode: Literal["agent", "scripted"]
    driver: Literal["camofox", "obscura"]
    perceptor: Literal["llm", "rule", "auto"]
    guard_policy: Literal["default"]
    budget: Budget
    discovery_path: Literal["direct", "aggregator"] = "direct"
    hermes_usd_per_million: HermesPrices | None = None
    hermes_target_hosts: list[str] | None = Field(default=None, min_length=1)


class Judge(Model):
    llm_profile: Literal["default", "judge"]


class NativeAudit(Strict):
    use_judge: bool = False


class Scout(Judge):
    out: str = "${run.root}/scout"


DEFAULT_REFINE_WORKERS = 3
DEFAULT_FAILURE_RATE = 0.10
DEFAULT_DEGRADED_RATE = 0.20


class Refine(Model):
    llm_profile: Literal["default", "refine"]
    max_calls: PositiveInt = 200
    max_failure_rate: float = Field(default=DEFAULT_FAILURE_RATE, ge=0, le=1)
    max_degraded_rate: float = Field(default=DEFAULT_DEGRADED_RATE, ge=0, le=1)
    workers: int = Field(default=DEFAULT_REFINE_WORKERS, ge=1, le=8)


class Gate(Strict):
    fail_on_degraded: bool = False


P1 = {"p1_root": "p1_set"}
P2 = {"p2_root": "p2_set"}
P3 = {"p3_root": "p3_set"}
T = {"task_views_root": "t_set"}
REFINED = {"refined_dir": "refined_dir"}
SCOUT = {"scout_dir": "scout_dir"}
REVIEW = ("archives_gate", "evidence_review")
DELIVERY = REVIEW + ("delivery_consistency", "p3_views")
SYNTH = "trajectory_synthesis"
BUILD = "trajectory_pipeline.orchestration.plugins.trajectory_synthesis:"

CHECK = "trajectory_pipeline.orchestration.plugins.validation:"
EVAL = "trajectory_pipeline.orchestration.plugins.evaluation:"

DELIVERY_SPECS = (
    StageSpec("task_generation", "sample", Sample, outputs={"plan": "plan"},
              effect="CREATE", resume_policy="REUSE",
              handler="trajectory_pipeline.orchestration.plugins.task_generation:sample"),
    StageSpec("task_execution", "preflight", Strict,
              handler="trajectory_pipeline.orchestration.plugins.task_execution:preflight"),
    StageSpec("task_execution", "run", Execution, {"plan": "plan"}, P1,
              ("preflight",), "CREATE", "CHECKPOINT", version="3",
              handler="trajectory_pipeline.orchestration.plugins.task_execution:run"),
    StageSpec("guardrail_flow", "archives_gate", Gate, P1, allow_continue=True,
              handler="trajectory_pipeline.orchestration.plugins.guardrail_flow:archives_gate"),
    StageSpec("guardrail_flow", "evidence_review", Strict, P1, {"review": "review_record"},
              ("archives_gate",), "CREATE", "MANUAL",
              handler="trajectory_pipeline.orchestration.plugins.guardrail_flow:evidence_review"),
    StageSpec(SYNTH, "refine", Refine, P1, REFINED, REVIEW, "CREATE", "CHECKPOINT",
              handler=BUILD + "refine"),
    StageSpec(SYNTH, "build_samples", Strict, P1 | REFINED, P2, REVIEW, "CREATE", "REUSE",
              handler=BUILD + "build_samples"),
    StageSpec(SYNTH, "build_views", Strict, P2, P3, REVIEW, "CREATE", "REUSE",
              handler=BUILD + "build_views"),
    StageSpec(SYNTH, "task_view", Strict, P1 | REFINED, T, REVIEW, "CREATE", "REUSE",
              handler=BUILD + "task_view"),
    StageSpec("validation", "p1_report", Strict, P1, {"report": "p1_report"}, required=False,
              allow_skip=True, allow_continue=True,
              handler="trajectory_pipeline.orchestration.plugins.validation:p1_report"),
    StageSpec("validation", "delivery_consistency", Gate, P2 | P3 | T,
              handler=CHECK + "delivery_consistency"),
    StageSpec("validation", "p3_views", Gate, P2 | P3, required_gates=("delivery_consistency",),
              handler=CHECK + "p3_views"),
    StageSpec("evaluation", "scorers", Judge, P1, {"report": "scores"}, DELIVERY,
              "CREATE", "RECONCILE", handler=EVAL + "scorers"),
    StageSpec("evaluation", "scout_run", Scout, P2, SCOUT, DELIVERY + ("scorers",),
              "CREATE", "RECONCILE", handler=EVAL + "scout_run"),
    StageSpec("evaluation", "scout_aggregate", Strict, SCOUT,
              {"candidates": "candidates", "stats": "scout_stats"},
              effect="CREATE", resume_policy="CHECKPOINT", handler=EVAL + "scout_aggregate"),
    StageSpec("validation", "scout_verify", Strict, SCOUT | T, required_gates=("scout_aggregate",),
              handler=CHECK + "scout_verify"),
)
SPECS = DELIVERY_SPECS + (
    StageSpec(SYNTH, "build_native", Strict, P1, {"native_root": "native_set"},
              REVIEW, "CREATE", "REUSE", version="4", handler=BUILD + "build_native"),
    StageSpec("evaluation", "native_audit", NativeAudit, P1 | {"native_root": "native_set"},
              {"report": "native_report", "events": "event_audit", "trajectories": "trajectory_audit"},
              REVIEW + ("build_native",), "CREATE", "RECONCILE",
              version="5", handler=EVAL + "native_audit"),
    StageSpec(SYNTH, "build_native_views", Strict, {"native_root": "native_set"}, P3 | T,
              ("build_native",), "CREATE", "CHECKPOINT", version="4", handler=BUILD + "build_native_views"),
    StageSpec("evaluation", "native_scout", Judge, {"native_root": "native_set"} | T,
              SCOUT | {"candidates": "candidates", "stats": "scout_stats"},
              ("build_native_views", "native_audit"), "CREATE", "RECONCILE", version="4", handler=EVAL + "native_scout"),
) + MAINTENANCE + GOLDEN
REGISTRY = {(spec.plugin, spec.stage): spec for spec in SPECS}
NATIVE_SCOUT_DELIVERY_SPECS = tuple(REGISTRY[key] for key in (
    ("task_generation", "sample"),
    ("task_execution", "preflight"),
    ("task_execution", "run"),
    ("guardrail_flow", "archives_gate"),
    ("guardrail_flow", "evidence_review"),
    (SYNTH, "build_native"),
    ("validation", "p1_report"),
    (SYNTH, "build_native_views"),
    ("evaluation", "native_audit"),
    ("evaluation", "native_scout"),
))
