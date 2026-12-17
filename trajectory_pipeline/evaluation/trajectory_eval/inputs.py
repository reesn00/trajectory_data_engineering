"""CLI 的输入装载：四种入口 → ``TrajectoryRecord`` 形状 + provenance。

**配置/输入问题一律抛 :class:`InputError`**（CLI 退 2、不产报告），
与「轨迹本身结构不可评」（落 ``invalid`` 行、照写报告、退 1）分开。

P3 视图直读的映射（设计方案 §1.1 没写死 P3 → record 的对应关系，这里定死）：

============================  ==========================================  ====================
目标字段                       来源                                        缺失时
============================  ==========================================  ====================
``trajectory_id``             ``<sid>_openai.json`` 文件名去后缀          不会缺
``messages`` / ``tools``      openai 视图                                 空 ⇒ 该行 invalid
``task_id`` / ``title`` /     ``<sid>_meta.json``                          整目录全缺 ⇒ 退 2；
``tool_surface``                                                           单条缺 ⇒ 该行 invalid
``driver``                    ``--archives`` 下同 sid 的 P1 存档          缺 ⇒ 只留 surface
``created_at``                同上的存档                                  缺 ⇒ 非致命 finding
``meta.run_config`` /         同上的存档                                  缺 ⇒ B-2 记「测不成」
``meta.candidates``
============================  ==========================================  ====================

红线：这里只读文件、只做映射，不落盘、不打印原文。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from trajectory_pipeline.evaluation.trajectory_eval import gold as goldmod
from trajectory_pipeline.evaluation.trajectory_eval.record import SCHEMA_VERSION
from trajectory_pipeline.projection import (
    projection_problems,
    tool_declaration_problems,
)

_OPENAI_SUFFIX = "_openai.json"


class InputError(Exception):
    """输入/配置问题：CLI 退 2，且**不产报告**。"""


@dataclass(frozen=True)
class LoadedInputs:
    records: list[dict[str, Any]]
    provenance: dict[str, Any]


def _read_json(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InputError(f"读不了 {path}：{exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise InputError(f"{path.name} 不是合法 JSON：{exc}") from exc


def _check_mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise InputError(f"{where} 不是 JSON 对象（实际是 {type(value).__name__}）")
    return value


def _expand(raw, path):
    from trajectory_pipeline.native_traces import project_run
    from trajectory_pipeline.sample_gate import has_native

    if not has_native(raw):
        return [dict(raw)]
    records = project_run(dict(raw), path.name)
    if not records:
        raise InputError(f"{path.name} 中没有 Hermes 节点")
    return records


def load_record(path: Path) -> LoadedInputs:
    """单份 TrajectoryRecord 或包含 Hermes 节点的 RunRecord。"""
    if not path.is_file():
        raise InputError(f"--record 文件不存在：{path}")
    raw = _check_mapping(_read_json(path), str(path))
    records = _expand(raw, path)
    return LoadedInputs(
        records=records,
        provenance={"mode": "record", "record": str(path.resolve()),
                    "records": len(records)},
    )


def load_records(path: Path, limit: int | None = None) -> LoadedInputs:
    """JSONL：每行一条 TrajectoryRecord 或一份 Hermes RunRecord。空行跳过，坏行报行号。"""
    if not path.is_file():
        raise InputError(f"--records 文件不存在：{path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise InputError(f"读不了 {path}：{exc}") from exc
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InputError(f"{path.name}:{lineno} 不是合法 JSON：{exc}") from exc
        records.extend(_expand(_check_mapping(raw, f"{path.name}:{lineno}"), path))
    if not records:
        raise InputError(f"{path.name} 里没有任何记录")
    if limit:
        records = records[:limit]
    return LoadedInputs(
        records=records,
        provenance={"mode": "records", "records_file": str(path.resolve()),
                    "records": len(records), "limit": limit},
    )


def _verify_view(
    views_dir: Path, sample_id: str, openai_view: Mapping[str, Any],
) -> None:
    """默认开：投影不一致的视图不许进评分（漂移档比没评更危险）。"""
    messages_path = views_dir / f"{sample_id}_messages.json"
    if not messages_path.is_file():
        raise InputError(
            f"{messages_path.name} 缺失——默认会做投影一致性检查；"
            "确实没有 messages 视图就显式加 --no-verify-views"
        )
    plain = _read_json(messages_path)
    if not isinstance(plain, list):
        raise InputError(f"{messages_path.name} 顶层必须是消息数组")
    openai_messages = openai_view.get("messages") or []
    problems = projection_problems(plain, openai_messages)
    problems += tool_declaration_problems(
        openai_view.get("tools") or [], openai_messages)
    if problems:
        head = "；".join(problems[:3])
        raise InputError(
            f"{sample_id} 的 openai 视图与 messages 投影不一致"
            f"（{len(problems)} 条）：{head}"
        )


def _load_archive(
    archives_dir: Path | None, sample_id: str, meta: Mapping[str, Any],
) -> Mapping[str, Any]:
    if archives_dir is None:
        return {}
    candidates = [
        archives_dir / str(meta.get("source_archive") or f"{sample_id}.json"),
        archives_dir / f"{sample_id}.json",
    ]
    for path in candidates:
        if path.is_file():
            return _check_mapping(_read_json(path), str(path))
    return {}


def _to_record(
    sample_id: str,
    openai_view: Mapping[str, Any],
    meta: Mapping[str, Any],
    archive: Mapping[str, Any],
) -> dict[str, Any]:
    run_config = archive.get("run_config")
    candidates = archive.get("candidates")
    return {
        "schema_version": SCHEMA_VERSION,
        "trajectory_id": sample_id,
        "task_id": str(meta.get("task_id") or archive.get("task_id") or ""),
        "title": str(meta.get("title") or archive.get("title") or ""),
        "created_at": str(archive.get("created_at") or ""),
        "driver": str(archive.get("driver") or ""),
        "tool_surface": str(meta.get("tool_surface") or ""),
        "messages": list(openai_view.get("messages") or []),
        "tools": list(openai_view.get("tools") or []),
        "meta": {
            "run_config": dict(run_config) if isinstance(run_config, Mapping) else {},
            "candidates": list(candidates) if isinstance(candidates, (list, tuple)) else [],
        },
    }


def load_views(
    views_dir: Path,
    archives_dir: Path | None = None,
    *,
    verify: bool = True,
    limit: int | None = None,
) -> LoadedInputs:
    """P3 交付视图目录 → 一批 record。

    单条缺 ``_meta.json`` 只让那一行 ``invalid``；**整目录一个都没有**
    说明路径指错了（或不是 P3 目录），直接退 2 比产一批评分更诚实。
    """
    if not views_dir.is_dir():
        raise InputError(f"--views 目录不存在：{views_dir}")
    paths = sorted(views_dir.glob(f"*{_OPENAI_SUFFIX}"))
    if not paths:
        raise InputError(
            f"{views_dir} 下没有 *{_OPENAI_SUFFIX}——这不是 P3 视图目录")
    if limit:
        paths = paths[:limit]

    records: list[dict[str, Any]] = []
    missing_meta: list[str] = []
    for path in paths:
        sample_id = path.name[: -len(_OPENAI_SUFFIX)]
        openai_view = _check_mapping(_read_json(path), str(path))
        meta_path = views_dir / f"{sample_id}_meta.json"
        meta: Mapping[str, Any] = {}
        if meta_path.is_file():
            meta = _check_mapping(_read_json(meta_path), str(meta_path))
        else:
            missing_meta.append(sample_id)
        if verify:
            _verify_view(views_dir, sample_id, openai_view)
        archive = _load_archive(archives_dir, sample_id, meta)
        records.append(_to_record(sample_id, openai_view, meta, archive))

    if len(missing_meta) == len(paths):
        raise InputError(
            f"{views_dir} 下 {len(paths)} 份 *_openai.json 全都没有配套"
            " *_meta.json，缺 task_id/title/tool_surface，无法映射"
        )
    return LoadedInputs(
        records=records,
        provenance={
            "mode": "views",
            "views": str(views_dir.resolve()),
            "archives": str(archives_dir.resolve()) if archives_dir else None,
            "records": len(records),
            "limit": limit,
            "missing_meta": missing_meta,
        },
    )


def load_gold(path: Path | None) -> goldmod.GoldSet | None:
    """金标 JSON；不可用是配置问题（退 2），不静默当没有金标。"""
    if path is None:
        return None
    if not path.is_file():
        raise InputError(f"--gold 文件不存在：{path}")
    parsed = goldmod.parse_gold(_check_mapping(_read_json(path), str(path)))
    if not parsed.valid:
        head = "；".join(parsed.problems[:3]) or "未知原因"
        raise InputError(f"金标不可用（{len(parsed.problems)} 条问题）：{head}")
    return parsed
