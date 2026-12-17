"""Immutable workspace publication. External requests always reconcile before reuse."""
import json
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from . import golden_specs, runner, transaction as tx
from .layout import RunLayout, confined, source_folder
from .planner import Plan, Step
from .registry import DELIVERY_SPECS
from .ledger import batch_lock, digest, exclusive, save


def files(root, folders, *, flat=False):
    names = set()
    for name in folders:
        directory = confined(root, Path(name))
        if directory.exists() and not directory.is_dir():
            raise ValueError("Invalid input directory")
        for path in directory.rglob("*"):
            confined(root, path.relative_to(root))
            if path.is_file():
                names.add(path.relative_to(root).as_posix())
    if flat:
        names.update(p.name for p in root.glob("*") if p.suffix in (".json", ".jsonl") and p.is_file())
    return tx.snapshot(root, names)


FOLDERS = ("golden", "calibration", "feedback")


def workspace_files(root):
    return files(root, FOLDERS)


def check_references(root, names):
    # Business loaders construct paths from IDs in frozen rows and view metadata.
    for name in names:
        if not name.endswith((".json", ".jsonl")):
            continue
        raw = tx.checked(tx.safe_path(root, name)).decode("utf-8-sig")
        def check(record):
            for key in ("sample_id", "trajectory_id", "golden_id", "task_id", "run_id", "source_archive"):
                value = record.get(key)
                if isinstance(value, str) and (any(c in value for c in ("/", "\\", ":"))
                                               or value in (".", "..")):
                    raise ValueError("Invalid file reference")
            return record
        if name.endswith(".jsonl"):
            for line in raw.splitlines():
                if line.strip():
                    json.loads(line, object_hook=check)
        else:
            json.loads(raw, object_hook=check)


def verified_delivery(data):
    layout = RunLayout(data)
    ledger = json.loads(tx.checked(layout.ledger))
    desc = ledger["plan"]
    if (ledger["decision"] != "go" or ledger["identity"] != digest(desc)
            or desc["scope"] != "delivery" or desc["batch_id"] != data.name
            or Path(desc["root"]) != data):
        raise tx.Conflict("Delivery not confirmed")
    plan = Plan(data.name, layout, (), "delivery")
    specs = {(s.plugin, s.stage): s for s in DELIVERY_SPECS}
    for item in desc["stages"]:
        spec = specs.pop((item["plugin"], item["stage"]))
        row = ledger["stages"][item["id"]]
        if row["status"] != "passed" or spec.version != item["version"]:
            raise tx.Conflict("Missing delivery check")
        runner.restore(plan, Step(item["id"], spec, item["params"], {}, (), True, "stop"), row)
    meta = json.loads(tx.checked(tx.safe_path(data, "scout/scout_meta.json")))
    if specs or meta.get("judgement_trustworthy") is not True:
        raise tx.Conflict("Untrusted Scout results")
    return digest(ledger)


def inputs(plan):
    params = plan.steps[0].params
    source = source_folder(plan, params["source"])
    prior = confined(source, Path("orchestration/run.json"))
    workspace = confined(source, Path("workspace"))
    if prior.exists():
        record = json.loads(tx.checked(prior))
        if record.get("scope") == "golden":
            if (record.get("phase") != "published" or not workspace.exists()
                    or record.get("outputs") != workspace_files(workspace)):
                raise tx.Conflict("Unpublished or changed workspace")
            if params["data_batch"] and params["data_batch"] != record["data_batch"]:
                raise tx.Conflict("Changed data batch")
            data = source_folder(plan, record["data_batch"])
        else:
            workspace = source
            data = source_folder(plan, params["data_batch"] or source.name)
    else:
        workspace = source
        data = source_folder(plan, params["data_batch"] or source.name)
    base = workspace_files(workspace)
    inbox = files(source, ("inbox",))
    folders = ("scout", "samples", "views", "task_views")
    if params.get("format") == "native":
        folders += ("native",)
    evidence = files(data, folders, flat=True)
    if not (base or evidence or inbox) and plan.steps[0].spec.stage != "rubric_changelog_check":
        raise ValueError("Empty source")
    if any("pending" in Path(n).parts or ".pending" in n or ".staging-" in n for n in base):
        raise tx.Conflict("Pending freeze")
    binding = {}
    if golden_specs.remote(plan.steps[0]) and plan.steps[0].spec.stage not in ("d10_judge", "trajectory_eval"):
        from .plugins import label_studio
        binding = label_studio.destination()
    if any(s.spec.stage == "from_scout" or (s.spec.plugin == "evaluation"
           and s.spec.effect == "EXTERNAL_WRITE") for s in plan.steps):
        binding["delivery"] = verified_delivery(data)
    identity = digest([runner.describe(plan), base, inbox, data.name, evidence, binding])
    return identity, source, workspace, data, base, inbox


def finish(plan, state):
    job = plan.layout.root
    pending, published = job / "pending", job / "workspace"
    if state["phase"] == "prepared":
        if pending.exists() == published.exists():
            raise tx.Conflict("Ambiguous publication")
        if pending.exists():
            if workspace_files(pending) != state["outputs"]:
                raise tx.Conflict("Changed workspace")
            pending.rename(published)
        state = dict(state, phase="published")
    if not published.is_dir() or workspace_files(published) != state["outputs"]:
        raise tx.Conflict("Changed publication")
    save(plan.layout.ledger, state)
    return state


async def execute(plan, *, dry_run=False, resume=False, approval=None, rollback=False):
    if rollback or plan.scope != "golden" or (resume and dry_run):
        raise ValueError("Invalid workspace operation")
    golden_specs.check(plan.steps)
    token, source, workspace, data, base, inbox = inputs(plan)
    step = plan.steps[0]
    remote = golden_specs.remote(step)
    protected = remote or step.spec.effect == "MUTATE"
    preview = dict(decision="preview", approval=token, exit_code=0, plan=runner.describe(plan),
                   data_batch=data.name, input_files=len(base) + len(inbox),
                   target={k: step.params[k] for k in ("version", "scope", "project_id", "limit",
                                                      "owner", "apply") if k in step.params})
    if dry_run:
        return preview
    if not resume and protected and (approval != token or not step.params.get("apply", True)):
        return dict(preview, decision="unauthorized", exit_code=2)
    check_references(workspace, base)
    check_references(source, inbox)
    check_references(data, files(data, ("scout", "views", "task_views")))
    job, ledger = plan.layout.root, plan.layout.ledger
    pending = job / "pending"
    lock = (batch_lock(job.parent / "golden_ls.lock") if step.spec.effect == "EXTERNAL_WRITE"
            else nullcontext())
    with lock, exclusive(ledger, resume):
        if resume:
            state = json.loads(tx.checked(ledger))
            if state["approval"] != token:
                raise tx.Conflict("Changed inputs")
            if state["phase"] in ("published", "prepared"):
                return finish(plan, state)
            if state["phase"] != "request" or step.spec.effect != "EXTERNAL_WRITE":
                return state
            if workspace_files(pending) != base:
                raise tx.Conflict("Changed pending files")
        else:
            state = dict(scope="golden", approval=token, data_batch=data.name, phase="running",
                         decision="insufficient", exit_code=2, stages={})
            state.update(schema=1, plan=preview["plan"], target=preview["target"])
            save(ledger, state)
            pending.mkdir()
            for name, expected in base.items():
                origin = tx.safe_path(workspace, name)
                dest = tx.safe_path(pending, name)
                tx.publish(dest, tx.checked(origin))
                if tx.fingerprint(dest) != expected:
                    raise tx.Conflict("Copy changed")
            for folder in FOLDERS:
                (pending / folder).mkdir(exist_ok=True)
        item = step
        try:
            if inputs(plan)[0] != token:
                raise tx.Conflict("Inputs changed")
            from .plugins import golden_loop
            for item in plan.steps:
                if item.spec.stage.startswith("ls_"):
                    from .plugins import label_studio
                    code = label_studio.run(item, pending, data, ledger, state, resume)
                else:
                    # Legacy human-readable diagnostics may contain evidence. Never log them.
                    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                        code = golden_loop.run(item, pending, source / "inbox", data)
                state["stages"][item.id] = dict(stage=item.spec.stage, exit_code=code)
                if code:
                    break
            if inputs(plan)[0] != token:
                raise tx.Conflict("Inputs changed")
            outputs = workspace_files(pending)
            for name in outputs:
                tx.checked(tx.safe_path(pending, name))
            state.update(phase="prepared", outputs=outputs, decision=("go", "blocked", "insufficient")[code],
                         exit_code=code)
            save(ledger, state)
            return finish(plan, state)
        except Exception as exc:
            return dict(decision="insufficient", exit_code=2, action="reconcile", stage=item.id,
                        error_type=type(exc).__name__)
