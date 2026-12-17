import json
from pathlib import Path
from urllib.parse import urlsplit

from trajectory_pipeline.executor.hermes_player import PlayerSession

base = Path(__file__).resolve().parent
cases = []
for folder in ["hermes_p15/real12", "hermes_p11_recheck/real06", "hermes_media_live/real10", "hermes_p15_retest/real13"]:
    for path in sorted((base.parent / folder).glob("*__*.json")):
        run = json.loads(path.read_bytes())
        for visit in run.get("visits", []):
            trace = visit.get("hermes_trace")
            if not trace:
                continue
            receipts = [json.loads(m["content"]) for m in trace["messages"] if m["role"] == "tool"]
            item = receipts[0]
            if not item.get("snapshot"):
                continue
            host = urlsplit(item["url"]).hostname
            session = PlayerSession(dict(title=run["title"], hosts=[host], steps=4), "offline")
            session.snapshot = item["snapshot"]
            session.last = (1, item["url"])
            session.steps = 1
            decision = session._decision("inspect", item)
            if run["task_id"] == "T012":
                assert not any(opt.get("ref") == "e9" for opt in decision["options"])
            else:
                assert decision["options"] == [{"action": "verify"}]
            cases.append(dict(archive=folder, task=run["task_id"], decision=decision))
assert len(cases) == 5
(base / "decisions.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf8")
for row in cases:
    print(row)
