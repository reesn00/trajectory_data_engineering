"""Strict YAML envelope. Stage-specific parameters are checked by the registry."""
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_-]{0,79}$")]
Profile = Literal["default", "agent", "refine", "judge"]
Failure = Literal["stop", "continue"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class Run(Strict):
    batch_id: Identifier
    root: str | None = Field(default=None, min_length=1)


class Defaults(Strict):
    on_fail: Failure = "stop"
    observation_mode: Literal["semantic", "window", "full"] = "semantic"
    llm_profile: Profile = "default"


class Stage(Strict):
    id: Identifier
    plugin: Identifier
    stage: Identifier
    params: dict[str, Any] = Field(default_factory=dict)
    needs: list[Identifier] | None = None
    when: bool = True
    on_fail: Failure | None = None


class Config(Strict):
    version: int = Field(alias="schema", ge=1, le=1)
    name: Identifier
    run: Run
    defaults: Defaults = Field(default_factory=Defaults)
    stages: list[Stage] = Field(min_length=1)


class Loader(yaml.SafeLoader):
    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise ValueError("不支持 YAML 别名")
        node = super().compose_node(parent, index)
        if node.tag == "tag:yaml.org,2002:bool" and node.value not in ("true", "false"):
            raise ValueError("布尔值必须使用 true 或 false")
        return node

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            if key.tag != "tag:yaml.org,2002:str" or key.value in seen:
                raise ValueError(f"第 {key.start_mark.line + 1} 行键重复或类型错误")
            seen.add(key.value)
        return super().construct_mapping(node, deep)


def from_mapping(raw: dict[str, Any]) -> Config:
    from trajectory_pipeline.executor.archive import scan_credentials

    if scan_credentials(str(raw)):
        raise ValueError("配置包含疑似凭据")
    return Config.model_validate(raw)


def parse(source: str) -> Config:
    from trajectory_pipeline.executor.archive import scan_credentials

    if scan_credentials(source):
        raise ValueError("配置包含疑似凭据")
    try:
        return from_mapping(yaml.load(source, Loader=Loader))
    except (yaml.YAMLError, ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("配置格式、字段或类型错误") from exc


def load(name: str) -> Config:
    path = Path(name)
    if path.name == name and not path.suffix:
        path = Path(__file__).parent / "configs" / (name + ".yaml")
    return parse(path.read_text(encoding="utf-8"))
