import json
from pathlib import Path
from urllib.parse import urlsplit

from trajectory_pipeline.common.atomic import write_json_atomic
from trajectory_pipeline.evaluation.trajectory_eval.acceptance import inspect_batch
from trajectory_pipeline.evaluation.trajectory_eval.negative import historical_card
from trajectory_pipeline.executor.hermes_access import compare_environments, page_barrier
from trajectory_pipeline.executor.hermes_player import verified_preview
from trajectory_pipeline.executor.negative_rules import pool_member_keys
from trajectory_pipeline.native_traces import project_run, rejection

base = Path(__file__).resolve().parent
outputs = base.parent
read = lambda p: json.loads(p.read_bytes())
pair = compare_environments(*[read(base / (name + ".json"))[0] for name in ["camoufox", "chrome"]])
assert pair["environment_difference"] and not pair["pool_eligible"]
manual = read(outputs / "hermes_p14/p14-human.json")
links = read(outputs / "hermes_p14/page-links.json")
assert manual["basis"] == "current" and manual["signed_by"] == "manual-review"
reference = {links[r["id"]]:r["access"] for r in manual["rows"]}
pair["prior_revisit"] = reference[pair["url"]]
write_json_atomic(base / "environment.json", pair)

expected = {("real06","T001"):"verified", ("real06","E002"):"evidence_insufficient",
            ("real10","E002"):"verified", ("real13","E001"):"partial_free",
            ("real13","T012"):"evidence_insufficient"}
results = []
for folder in ("hermes_p11_recheck/real06","hermes_media_live/real10","hermes_p15_retest/real13"):
    root = outputs / folder
    report = inspect_batch(root)
    write_json_atomic(base / (root.name + ".json"), report)
    assert report["collection"]["negative_pool"]["matches"]
    for target in report["targets"]:
        run = read(root / target["source"])
        rec, = [r for r in project_run(run) if r["trajectory_id"] == target["trajectory_id"]]
        ctx = rec["meta"]["execution"]
        key = (root.name, run["task_id"])
        observed = target["access_diagnosis"]
        assert observed == expected.pop(key)
        assert (rejection(rec) is None) == (observed == "verified")
        pool = pool_member_keys(run)
        assert bool(pool) == (observed == "partial_free")
        if pool:
            assert verified_preview(ctx["evidence"], ctx["title"])
            assert reference[ctx["landed_url"]] == observed
        if key == ("real10","E002"):
            assert report["transitions"]["source_changed"] == 1
        results.append(dict(scope="hermes_archive",task=run["task_id"],batch=root.name,
                            host=urlsplit(ctx["landed_url"]).hostname,decision=observed,
                            pool=bool(pool),training=rejection(rec) is None))
assert not expected
old = Path("C:/Users/klpc/workspace/code/items/simulation_controller/trajectory_pipeline/output/pipeline")
for stem, i, barrier in [("E028__023b8837",3,"login_required"),("E004__1442e513",3,"broken"),
                         ("T021__dfdd9a70",5,"wrong_content")]:
    path=old/(stem+".json")
    card=historical_card(path,i)
    source=read(path)
    page=source["visits"][i]["site_obs"]
    assert links[card["id"]]==page["url"]
    evidence={k:page[k] for k in ("url","page_title","body_text","video_tag_count","elements_total","iframe_count")}
    observed=page_barrier(evidence,source["title"])
    assert observed==barrier,(observed,barrier)
    results.append(dict(scope="legacy_page_only",task=source["task_id"],host=urlsplit(page["url"]).hostname,
                        decision=observed,prior_revisit=reference[page["url"]],pool=None,training=None))
write_json_atomic(base/"regression.json",dict(sites=len({r["host"] for r in results}),cases=results))
print(results)
