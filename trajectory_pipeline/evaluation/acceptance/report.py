"""Acceptance policy and human-readable diagnostics."""

import json
from collections import Counter
from pathlib import Path

from trajectory_pipeline.common.atomic import write_json_atomic, write_text_atomic

CHECKS = {
    "ENG01": ("单任务生成", "taskgen/sampler.py", "核对种子、任务 ID、用户原文和计划条数。"),
    "ENG02": ("编排阶段", "orchestration/runner.py", "查看 run.json 中最早未通过的阶段，修复后重跑。"),
    "ENG03": ("真实执行", "executor/hermes_runtime.py", "核对 Hermes 版本、插件、浏览器和模型请求记录，排除模拟数据。"),
    "ENG04": ("归档及事件", "executor/task_events.py", "对照采集台账与 P1 原件，重新采集缺失事件。"),
    "ENG05": ("投影一致性", "assembler/native.py", "从原件重新组装并比对训练文件、节点及监督索引。"),
    "ENG06": ("动作说明", "common/action_summaries.py", "逐步核对空白位置、来源、动作 ID 与样本指纹。"),
    "ENG07": ("LS 本地导出", "evaluation/ls_bridge/exporter.py", "检查任务视图和导出 openai_text 与训练行的一致性。"),
    "H01": ("数据格式", "assembler/native.py", "检查训练行、角色及消息字段的 JSON 类型。"),
    "H02": ("工具声明", "assembler/search_projection.py", "核对工具声明与当轮授权范围。"),
    "H03": ("执行环境", "executor/retrieval_worker.py", "在原始请求中记录系统、终端、时间和应用，勿用合成环境替代。"),
    "H04": ("消息协议", "retrieval_traces.py", "按调用 ID 核对顺序、唯一性和对应回执。"),
    "H05": ("轨迹完整性", "executor/hermes_checkpoint.py", "检查丢失回执、异常截断和最终回答。"),
    "H06": ("工具参数", "executor/retrieval_worker.py", "按 schema 修复参数类型、枚举和必填字段。"),
    "H07": ("结果追溯", "assembler/task_trajectory.py", "核对事件、节点、工具结果和投影映射。"),
    "H08": ("组件依据", "executor/hermes_player.py", "核对上一步快照的控件用途、ref、链接目标和浏览器实际点击或搜索记录。"),
    "H09": ("目标正片播放", "executor/hermes_player.py", "检查同页媒体进度、标题、广告和访问限制。"),
    "H10": ("答案事实", "executor/retrieval.py", "核对网址和实测集数。删除无证据的登录、免费或全片可播承诺，注明未验证范围。"),
    "S01": ("助手身份及权限", "executor/retrieval_worker.py", "核对提示词与真实工具权限。"),
    "S02": ("任务理解", "executor/retrieval.py", "核对片名、版本和用户要求的范围。"),
    "S03": ("说明忠实性", "common/action_summaries.py", "对照前序观察，删除提前断言的事实。"),
    "S04": ("探索合理性", "executor/retrieval_worker.py", "核对选站、重复动作、恢复和停止依据。"),
    "S05": ("网站、内容和结论", "executor/retrieval.py", "对照站点、媒体及用户要求，校正答复范围。"),
}


_SCENARIO = ("场景命中与断言", "evaluation/acceptance/scenarios.py", "核对站点实测路径，未命中时补采对应场景。")


def finding(code: str, status: str, detail: str, location: str = "", score: int | None = None) -> dict:
    name, module, fix = _SCENARIO if code == "SC01" else CHECKS[code]
    return dict(code=code, name=name, status=status, detail=detail, location=location,
                score=score, module=module, fix=fix)


def decide(rows: list[dict]) -> str:
    states = {r["status"] for r in rows}
    if "FAIL" in states:
        return "FAIL"
    if "BLOCKED" in states:
        return "BLOCKED"
    if (set(CHECKS) != {r["code"] for r in rows if r["code"] != "SC01"} or states - {"PASS", "N/A"}
            or any(r["status"] == "N/A" and r["code"] != "H08" for r in rows)):
        return "REVIEW"
    return "PASS"


def publish(out: Path, rows: list[dict], meta: dict) -> dict:
    """Publish one immutable local report directory. No network or LS writes."""
    status = decide(rows)
    seen = {r["code"] for r in rows}
    rows = rows + [finding(k, "NOT_RUN", "前置条件未满足。") for k in CHECKS if k not in seen]
    case = "E2E-" + meta.get("scenario", "001")
    report = dict(meta, case=case, version="1.0", status=status,
                  eligible_for_scoring=status == "PASS" and meta.get("production_review") == "passed",
                  counts=dict(Counter(r["status"] for r in rows)), checks=rows)
    issues = [r for r in rows if r["status"] not in {"PASS", "N/A", "NOT_RUN"} or r["score"] == 4]
    summary = {"PASS": "适用检查全部通过。", "FAIL": "有明确缺陷，修复后复测。",
               "BLOCKED": "运行条件受阻，恢复后复测。", "REVIEW": "证据不完整或存在争议，需复核。"}
    lines = [f"# {case} · {status}", "", f'批次 {meta["batch"]} · {meta["mode"]}',
             "", summary[status], f'正式证据复核状态为 {meta.get("production_review", "not_run")}。'
             "本次未上传 LS。", "", "## 诊断与复测", ""]
    if not issues:
        lines.extend(["没有需要返工或复核的项目。", ""])
    for r in issues:
        lines.extend([f'### {r["code"]} {r["name"]} · {r["status"]}', "",
                      f'{r["location"]} {r["detail"]}', "",
                      f'优先检查 `{r["module"]}`。{r["fix"]}', ""])
    lines.extend(["## 检查明细", "", "| 项目 | 结果 | 分数 | 位置与依据 |", "|---|---|---|---|"])
    for r in rows:
        detail = (r["location"] + " " + r["detail"]).replace("|", "｜").replace("\n", " ")
        lines.append(f'| {r["code"]} {r["name"]} | {r["status"]} | {r["score"] or "—"} | {detail} |')
    write_text_atomic(out / "report.md", "\n".join(lines) + "\n")
    write_text_atomic(out / "findings.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in issues))
    write_json_atomic(out / "report.json", report)
    return report
