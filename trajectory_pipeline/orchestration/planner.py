"""Resolve dependencies before importing any stage handler."""
import re
from dataclasses import dataclass, replace
from typing import Any

from pydantic import ValidationError

from .config import Config
from .contracts import StageSpec
from .layout import RunLayout
from . import golden_specs, maintenance_specs
from .registry import DELIVERY_SPECS, Model, REGISTRY

REFERENCE = re.compile(r"\$\{stages\.([\w-]+)\.artifacts\.(\w+)\}")


@dataclass(frozen=True)
class Step:
    id: str
    spec: StageSpec
    params: dict[str, Any]
    inputs: dict[str, tuple[str, str]]
    needs: tuple[str, ...]
    enabled: bool
    on_fail: str


@dataclass(frozen=True)
class Plan:
    batch_id: str
    layout: RunLayout
    steps: tuple[Step, ...]
    scope: str


def plan(config: Config) -> Plan:
    run = config.run
    layout = RunLayout.create(run.batch_id, run.root)
    steps: dict[str, Step] = {}
    producers: dict[str, str] = {}
    for row in config.stages:
        spec = REGISTRY.get((row.plugin, row.stage))
        if not spec or spec.runner != "inprocess":
            raise ValueError(f"{row.id}: 未登记的阶段或执行方式")
        # One output namespace per batch. Duplicate producers would alias its files.
        if row.id in steps or spec.stage in producers:
            raise ValueError(f"{row.id}: 重复 id 或阶段")
        on_fail = row.on_fail or config.defaults.on_fail
        if on_fail == "continue" and not (spec.effect == "READ_ONLY" and spec.allow_continue):
            raise ValueError(f"{row.id}: 禁止 continue")
        if not row.when and (spec.required or not spec.allow_skip):
            raise ValueError(f"{row.id}: 必需阶段不可跳过")
        params = row.params.copy()
        needs = row.needs if row.needs is not None else list(steps)[-1:]
        dependencies = dict.fromkeys(needs)
        inputs = {}
        for key, kind in spec.inputs.items():
            value = params.pop(key, None)
            match = REFERENCE.fullmatch(value) if isinstance(value, str) else None
            if not match:
                raise ValueError(f"{row.id}: {key} 必须引用上游产物")
            owner, name = match.groups()
            if owner not in steps or steps[owner].spec.outputs.get(name) != kind:
                raise ValueError(f"{row.id}: {key} 来源或类型错误")
            inputs[key] = (owner, name)
            dependencies[owner] = None
        for gate in spec.required_gates:
            if gate not in producers:
                raise ValueError(f"{row.id}: 缺少强制门禁 {gate}")
            dependencies[producers[gate]] = None
        if any(k not in steps or not steps[k].enabled for k in dependencies):
            raise ValueError(f"{row.id}: 依赖缺失、前向引用或依赖已跳过")
        if issubclass(spec.params_schema, Model):
            params.setdefault("llm_profile", config.defaults.llm_profile)
        try:
            params = spec.params_schema.model_validate(params).model_dump()
        except ValidationError as exc:
            raise ValueError(f"{row.id}: 参数名、类型或范围错误") from exc
        if spec.stage == "sample" and params.get("entry_query") is None:
            params.pop("entry_query", None)
        if spec.stage == "sample" and not params.get("login_check"):
            params.pop("login_check", None)
        if spec.params_schema is golden_specs.ScoutUpload and params["purpose"] is None:
            params.pop("purpose")
        if spec.stage == "run" and params.get("workers") == 1:
            params.pop("workers")
        if spec.stage == "run" and params.get("engine") is None:
            params.pop("engine", None)
        if spec.stage == "run" and params.get("hermes_usd_per_million") is None:
            params.pop("hermes_usd_per_million", None)
        if spec.stage == "run" and params["executor_mode"] == "agent":
            params["agent_runtime"] = "hermes"
        if spec.plugin == "task_execution" and params.get("hermes_target_hosts") is None:
            params.pop("hermes_target_hosts", None)
        if spec.stage == "refine":
            for key in ("workers", "max_failure_rate", "max_degraded_rate"):
                if key not in row.params:
                    params.pop(key)
        if "out" in params:
            target = "plan.json" if spec.stage == "sample" else "scout"
            if params["out"] not in (target, "${run.root}/" + target):
                raise ValueError(f"{row.id}: 输出必须匹配批次布局")
            params["out"] = target
        if spec.stage in {"build_samples", "build_views", "task_view", "refine"}:
            params["observation_mode"] = config.defaults.observation_mode
        steps[row.id] = Step(row.id, spec, params, inputs, tuple(dependencies), row.when, on_fail)
        producers[spec.stage] = row.id

    if any((s.spec.plugin, s.spec.stage) in golden_specs.KEYS for s in steps.values()):
        ordered = tuple(steps.values())
        golden_specs.check(ordered)
        return Plan(run.batch_id, layout, ordered, "golden")
    if maintenance_specs.NAMES.intersection(producers):
        ordered = tuple(steps.values())
        maintenance_specs.check(ordered)
        return Plan(run.batch_id, layout, ordered, "maintenance")
    if "preflight" in producers:
        if "run" not in producers:
            raise ValueError("预检必须绑定采集阶段")
        check = steps[producers["preflight"]]
        target = steps[producers["run"]]
        owner, _ = target.inputs["plan"]
        if list(steps).index(owner) >= list(steps).index(check.id):
            raise ValueError("计划必须在预检前生成")
        steps[check.id] = replace(check, params=target.params, inputs=target.inputs,
                                  needs=tuple(dict.fromkeys((*check.needs, owner))))
        native = target.params["executor_mode"] == "agent"
        if not native and target.params.get("workers", 1) != 1:
            raise ValueError("采集并发只支持 Hermes")
        if native and target.params["driver"] != "camofox":
            raise ValueError("Hermes 需要 camofox")
        if not native and target.params.get("hermes_target_hosts"):
            raise ValueError("hermes_target_hosts 需要 agent 模式和 build_native")
        if native and {"build_samples", "task_view", "refine"}.intersection(producers):
            raise ValueError("Hermes 采集请使用 build_native 导出")
        if not native and "build_native" in producers:
            raise ValueError("build_native 需要 Hermes 采集")
    if "native_audit" in producers:
        scope = "native_scout_delivery" if "native_scout" in producers else "native_delivery"
        return Plan(run.batch_id, layout, tuple(steps.values()), scope)
    delivery = "scout_run" in producers
    if delivery and any(s.stage not in producers or not steps[producers[s.stage]].enabled
                        for s in DELIVERY_SPECS):
        raise ValueError("Scout 交付需要完整采集、检查和验证链")
    if not any(s.enabled for s in steps.values()):
        raise ValueError("没有可执行阶段")
    return Plan(run.batch_id, layout, tuple(steps.values()), "delivery" if delivery else "partial")
