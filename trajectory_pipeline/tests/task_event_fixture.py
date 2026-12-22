"""Offline event producers for synthetic Hermes runs."""
import json
from pathlib import Path

from trajectory_pipeline.executor.task_events import TaskEvents, WorkerEvents, action, record


def journal(root: Path, run: dict, tid: str = "task_1") -> None:
    run["run_id"] = run.get("run_id") or "a"
    run["user_prompt"] = run.get("user_prompt") or "找到星河的可播放网址"
    if not run["steps"]:
        run["steps"].append({"action": {"tool": "goto", "params": {"url": run["search_url"]}}})
    stream = TaskEvents(root, batch_id=run["batch_id"], task_id=run["task_id"],
                        run_id=run["run_id"], trajectory_id=tid)
    with stream.capture(run["user_prompt"], run["title"], run["provenance"]):
        for i, step in enumerate(run["steps"]):
            with action("season_search" if i else "search", step["action"]["params"]) as receipt:
                receipt["result"] = {"page_title": "搜索结果"}
        record("guardrail", "filter_candidates", result={"accepted": run["candidates"]})
        for node in run["intermediates"] + run["visits"]:
            trace = node.get("hermes_trace")
            if not trace:
                continue
            uid = trace["trajectory_id"]
            path = root / "events" / "workers" / (uid + ".json")
            with stream.worker(dict(trajectory_id=uid, url=node["url"]), path) as output:
                worker = WorkerEvents(path.with_suffix(".events.jsonl"), uid)
                messages = trace["messages"]
                for msg, response in zip(messages[2:-1:2], messages[3::2], strict=True):
                    call, = msg["tool_calls"]
                    function = call["function"]
                    args = json.loads(function["arguments"])
                    worker.request(call["id"], function["name"], args)
                    worker.enter()
                    if args.get("action") == "verify":
                        for field in ("first", "second"):
                            sample = trace["evidence"][field]
                            worker.invoke("sample", {}, lambda: {"result": {"sample": sample}})
                    else:
                        worker.invoke("navigate", {"url": node["url"]}, lambda: {"success": True})
                    worker.reply(call["id"], "ok", response["content"])
                output["trace"] = dict(trace, meta={"status": "completed"})
    run["event_manifest"] = stream.finish(run)
