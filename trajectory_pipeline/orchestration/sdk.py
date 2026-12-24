"""In-process API for configured pipelines."""
from copy import deepcopy
from pathlib import Path
from typing import Any, Self

from . import runner
from .config import Config, from_mapping, load
from .planner import plan
from .registry import PLUGINS, SPECS


def _merge(target, changes):
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = deepcopy(value)


class Pipeline:
    """A validated, independently configurable pipeline for one batch."""

    def __init__(self, config: Config | dict[str, Any], *, batch_id: str | None = None) -> None:
        raw = config.model_dump(by_alias=True) if isinstance(config, Config) else deepcopy(config)
        if batch_id is not None and isinstance(raw.get("run"), dict):
            raw["run"]["batch_id"] = batch_id
        self._config = from_mapping(raw)
        self._plan = plan(self._config)

    @classmethod
    def from_config(cls, source: str | Path | Config | dict[str, Any], *,
                    batch_id: str | None = None) -> Self:
        """Load a preset, YAML file, Config or equivalent Python dictionary."""
        if isinstance(source, (str, Path)):
            source = load(str(source))
        return cls(source, batch_id=batch_id)

    @staticmethod
    def list_stages() -> dict[str, dict[str, str]]:
        return {
            plugin: {s.stage: "ready" if s.handler else "declared"
                     for s in SPECS if s.plugin == plugin}
            for plugin in PLUGINS
        }

    def configure(self, stage_id: str, **params: Any) -> Self:
        """Merge stage parameters atomically, preserving unspecified nested values."""
        raw = self._config.model_dump(by_alias=True)
        for stage in raw["stages"]:
            if stage["id"] == stage_id:
                _merge(stage["params"], params)
                break
        else:
            raise ValueError(f"未知阶段 ID {stage_id}")
        candidate = from_mapping(raw)
        self._plan = plan(candidate)
        self._config = candidate
        return self

    def validate(self) -> dict[str, Any]:
        """Return a detached description of the validated plan without running it."""
        return deepcopy(runner.describe(self._plan))

    async def run(self, *, dry_run: bool = False, approval: str | None = None) -> dict[str, Any]:
        return await self._execute(dry_run=dry_run, approval=approval)

    async def resume(self, *, approval: str | None = None) -> dict[str, Any]:
        return await self._execute(resume=True, approval=approval)

    async def rollback(self, *, dry_run: bool = False, approval: str | None = None) -> dict[str, Any]:
        return await self._execute(rollback=True, dry_run=dry_run, approval=approval)

    async def _execute(self, *, resume=False, rollback=False, dry_run=False, approval=None):
        current = self._plan
        if current.scope in ("maintenance", "golden"):
            options = dict(resume=resume, rollback=rollback, dry_run=dry_run, approval=approval)
            try:
                if current.scope == "golden":
                    from . import golden

                    return await golden.execute(deepcopy(current), **options)
                from . import maintenance

                return await maintenance.execute(deepcopy(current), **options)
            except Exception as exc:
                raise ValueError("操作未完成，请检查授权、指纹、运行锁和事务台账") from exc
        if rollback:
            raise ValueError("仅治理和黄金集流程支持回滚")
        if dry_run:
            return self.validate()
        return await runner.execute(deepcopy(current), resume=resume)

    async def retry(self, attempt: int, *, dry_run: bool = False,
                    resume: bool = False) -> dict[str, Any]:
        from .retry import retry

        if self._plan.scope in ("maintenance", "golden"):
            raise ValueError("治理和黄金集流程不支持 retry")
        try:
            return await retry(deepcopy(self._plan), attempt, dry_run=dry_run, resume=resume)
        except Exception as exc:
            raise ValueError("重试失败，请核对来源、提交回执及目标目录") from exc
