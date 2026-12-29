"""Checks on the exact exported training rows and their source evidence."""

import json
from pathlib import Path

from jsonschema import Draft202012Validator, SchemaError

from trajectory_pipeline.assembler.native_views import task_views
from trajectory_pipeline.assembler.search_projection import browser_reference
from trajectory_pipeline.common.atomic import write_json_atomic
from trajectory_pipeline.evaluation.ls_bridge.exporter import export_trajectory_one
from trajectory_pipeline.evaluation.scout.native import select_targets, write_native_scout
from trajectory_pipeline.evaluation.trajectory_eval.rubric_v2 import _environment
from trajectory_pipeline.projection import (
    BROWSER_DISCOVERY_VERSION,
    LEGACY_BROWSER_DISCOVERY,
    tool_declaration_problems,
)

from .report import finding


def check_training(sample: dict, node: dict, verdict: dict, line: int) -> list[dict]:
    """Check projected calls in their own tool scope, including expanded search operations."""
    loc = f"training.jsonl:{line}"
    messages = sample["messages"]
    tools = sample["tools"]
    items = verdict["items"]
    errors = {code: [] for code in ("H01", "H02", "H03", "H04", "H05", "H06")}
    if not isinstance(messages, list) or len(messages) < 3 or not isinstance(tools, list):
        return [finding("H01", "FAIL", "缺少有效消息或工具数组", loc)]
    errors["H02"].extend(tool_declaration_problems(tools, messages))
    schemas = {}
    for tool in tools:
        fn = tool["function"]
        schema = fn["parameters"]
        if fn["name"] in schemas or '"$ref"' in json.dumps(schema) or '"$dynamicRef"' in json.dumps(schema):
            errors["H02"].append(fn["name"])
            continue
        try:
            Draft202012Validator.check_schema(schema)
            schemas[fn["name"]] = Draft202012Validator(schema)
        except SchemaError:
            errors["H02"].append(fn["name"])
    for code, dim in (("H02", "A1"), ("H03", "A2"), ("H04", "A4"), ("H05", "A5")):
        errors[code].extend(items[dim]["reasons"])
    errors["H03"].extend(_environment(messages[0]["content"])["reasons"])
    if items["B1"]["score"] != 5:
        errors["H06"].append(f'原始参数 {items["B1"]["messages"]}')
    reference_text = set()
    if "tool_search" in schemas or "tool_describe" in schemas:
        version = LEGACY_BROWSER_DISCOVERY if messages[2].get("role") == "user" else BROWSER_DISCOVERY_VERSION
        reference = browser_reference(node["trajectory_id"], version)
        turns = reference["messages"]
        if messages[2:2 + len(turns)] != turns or tools[:len(reference["tools"])] != reference["tools"]:
            errors["H04"].append("浏览器工具参考会话或声明与原件不同")
        elif version == LEGACY_BROWSER_DISCOVERY:
            # 仅旧版整段复制的问答需要例外，当前格式的每一轮都必须通过常规配对校验。
            reference_text = {i for i, m in enumerate(turns, 2) if m["role"] != "tool" and not m.get("tool_calls")}
    seen = set()
    pending = None
    for i, msg in enumerate(messages):
        if i in reference_text:
            continue
        role = msg.get("role")
        expected = ("system" if i == 0 else "user" if i == 1 else
                    "tool" if pending is not None else "assistant")
        if role != expected:
            errors["H04"].append(f"messages[{i}] 应为 {expected}")
        if msg.get("truncated") or msg.get("finish_reason") == "length":
            errors["H05"].append(f"messages[{i}] 截断")
        if role == "assistant" and i < len(messages) - 1:
            calls = msg.get("tool_calls") or []
            if len(calls) != 1:
                errors["H04"].append(f"messages[{i}] 调用数量异常")
                continue
            call = calls[0]
            pending = call.get("id")
            if not pending or pending in seen or call.get("type") != "function":
                errors["H04"].append(f"messages[{i}] 调用标识异常")
            seen.add(pending)
            fn = call["function"]
            validator = schemas.get(fn["name"])
            try:
                args = json.loads(fn["arguments"])
            except (TypeError, ValueError):
                args = None
            if not isinstance(args, dict) or not validator or not validator.is_valid(args):
                errors["H06"].append(f'messages[{i}] {fn["name"]}')
        else:
            if not isinstance(msg.get("content"), str) or not msg["content"].strip():
                errors["H05"].append(f"messages[{i}] 内容缺失")
            if msg.get("tool_calls"):
                errors["H04"].append(f"messages[{i}] 意外调用")
            if role == "tool":
                if not pending or msg.get("tool_call_id") != pending:
                    errors["H04"].append(f"messages[{i}] 回执错配")
                pending = None
    if pending or not seen or messages[-1]["role"] != "assistant":
        errors["H05"].append("无完整调用或缺最终答复")
    if messages[1] != node["messages"][1] or messages[-1] != node["messages"][-1]:
        errors["H05"].append("任务输入或最终答案与原件不同")
    checks = [finding(k, "FAIL" if v else "PASS", "、".join(dict.fromkeys(v)) or "核对通过", loc)
              for k, v in errors.items()]
    b2 = items["B2"]
    checks.append(finding("H07", "PASS" if b2["score"] == 5 else
                          "FAIL" if b2["state"] == "conflicting" else "REVIEW", b2["reason"], loc))
    checks.append(check_controls(verdict))
    return checks


def check_controls(verdict: dict) -> dict:
    b3 = verdict["items"]["B3"]
    controls = b3["controls"]
    status = ("N/A" if not controls else "FAIL" if b3["score"] == 2 else
              "PASS" if all(s == "observed" for _, s in controls) else "REVIEW")
    return finding("H08", status, str(controls) if controls else "本节点未引用控件",
                   verdict["trajectory_id"])


def ls_preview(root: Path, samples: list[dict]) -> dict[str, str]:
    """Exercise the production LS exporter inside a temporary rebuild, without an LS client."""
    folder = root / "native"
    views = []
    (root / "task_views").mkdir()
    for view in task_views(folder):
        path = root / "task_views" / (view["trajectory_id"] + ".json")
        write_json_atomic(path, view)
        views.append(path)
    targets = select_targets(folder, views)
    scout = root / "scout"
    scout.mkdir()
    stats = write_native_scout(targets, scout, llm_client=None)
    record = json.loads((scout / "trajectory_candidates.jsonl").read_text("utf8"))
    task, _, hits = export_trajectory_one(record, "quarantine", task_views_root=root)
    expected = "\n\n".join(json.dumps(s, ensure_ascii=False, indent=2, allow_nan=False) for s in samples)
    if hits or not task or task["data"]["openai_text"] != expected:
        raise ValueError("LS projection differs from training")
    return stats["target_hashes"]
