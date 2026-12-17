import asyncio, dataclasses, json, sys, time, uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from trajectory_pipeline import collection as c
from trajectory_pipeline.executor import actions
from trajectory_pipeline.executor.branches import RunLedger
from trajectory_pipeline.executor.orchestrator import RunRecord
from trajectory_pipeline.executor.steps.search import Candidate
from trajectory_pipeline.native_traces import check_credentials
from trajectory_pipeline.common.atomic import write_json_atomic

base = Path("C:/Users/klpc/workspace/code/items")
source_root = base/"simulation_controller/trajectory_pipeline/output/pipeline"
seeds = {
    "E001": (source_root/"E001__57bbf995.json", "vip.1905.com"),
    "T012": (source_root/"T012__8c050356.json", "v.qq.com"),
}
from trajectory_pipeline.assembler.contracts import output_contract
from trajectory_pipeline.executor.plan import PlannedTask, LoadedPlan
folder = Path("outputs/hermes_p15_retest/real13")
folder.mkdir(parents=True, exist_ok=True)
params = dict(llm_profile="agent", driver="camofox", executor_mode="agent", workers=2,
              hermes_target_hosts=[host for _,host in seeds.values()], perceptor="llm",
              budget=dict(max_candidates=1,agent_max_steps=6,per_site_timeout_s=300,hermes_wait_s=210))
jobs, urls, times = [], {}, {}
for task,(source,host) in seeds.items():
    old = json.loads(source.read_text("utf8"))
    url, = [v["url"] if task=="T012" else v["landed_url"] for v in old["visits"]
            if urlsplit(v.get("landed_url") or "").hostname == host
            and (task!="T012" or v["landed_url"]=="https://v.qq.com/error.html")]
    assert url.startswith("https://" + host + "/") and old["task_id"] == task
    urls[task] = url
    jobs.append(PlannedTask(len(jobs),task,"",old["title"],old["title"],old["user_prompt"],"direct",False,
        dict(seed_archive=source.name,scope="direct_site_revisit",captured_at=datetime.now(timezone.utc).isoformat(),
             output_contract=dict(output_contract(task)))))
assert [j.task_id for j in jobs]==["E001","T012"]
plan=LoadedPlan("real13",tuple(jobs),(),batch_id=folder.name)
fingerprint=c._digest([job.to_json() for job in jobs])
def event(task,key):
    times.setdefault(task,{})[key]=round(time.monotonic()-start,3)
    write_json_atomic(folder.parent/"times.json",times)
    print(task,key,times[task][key],flush=True)

class Direct(c.Orchestrator):
    async def run(self,task_id,title,*,user_prompt,provenance,**kwargs):
        task=task_id
        url=urls[task]
        driver=self._driver
        started=time.monotonic()
        event(task,"start")
        try:
            ledger = RunLedger(task_id=task)
            candidate = Candidate(url,title,1)
            cfg = dict(dataclasses.asdict(self._cfg),target_runtime="hermes",hermes_target_hosts=params["hermes_target_hosts"])
            record = RunRecord(task,title,title,url,driver="camofox",ledger=ledger,
                user_prompt=user_prompt,executor_mode="agent",perceptor="llm",
                candidate_source="archive_seed",candidates=[candidate],run_config=cfg,provenance=provenance)
            step = record.steps.act(actions.goto(url))
            await driver.goto(url)
            record.search_obs = await driver.observe(max_chars=self._cfg.max_chars)
            record.steps.settle(step,record.search_obs)
            record.fingerprint = dict(driver.fingerprint or {})
            if urlsplit(record.search_obs.url).hostname != seeds[task][1]:
                raise ValueError("host changed")
            self._perceptor.llm_calls=record.llm_calls
            event(task,"visit")
            result = await self._visit_guarded(candidate,ledger,record,title=title,host_counts={},max_per_host=1)
            record.visits.append(result)
            record.elapsed_ms=int(1000*(time.monotonic()-started))
            check_credentials(json.dumps(record.to_json(),ensure_ascii=False))
            event(task,"done")
            return record
        except Exception as exc:
            print(task,type(exc).__name__,flush=True)
            raise
c.Orchestrator=Direct
execute=c.HermesRuntime._execute
async def timed(self,job):
    if job.get("probe"):
        return await execute(self,job)
    event(job["task_id"],"worker_start")
    try:
        return await execute(self,job)
    finally:
        event(job["task_id"],"worker_end")
c.HermesRuntime._execute=timed
async def main():
    global start
    await c.preflight(folder,params)
    start=time.monotonic()
    def checkpoint(data):
        write_json_atomic(folder.parent/"checkpoint.json",data)
    result=await c.collect(folder,plan,fingerprint,params,checkpoint,recovering=False)
    event("batch","end")
    out=dataclasses.asdict(result)
    out["pool_matches"]=c.pool_matches_commit(folder,folder.name,[p.name for p in result.paths])
    print(out,flush=True)
    write_json_atomic(folder.parent/"batch.json",json.loads(json.dumps(out,default=str)))
asyncio.run(main())