"""Prepare blind v2 calibration forms and compare signed reviews offline."""

import json
from collections import Counter
from pathlib import Path

from trajectory_pipeline.evaluation.golden.signatures import is_human_signature
from trajectory_pipeline.evaluation.trajectory_eval.report import fingerprint


def _units(run):
    yield "task", run
    for index, node in enumerate(run["nodes"]):
        yield f"{index}:{node['trajectory_id']}", node


def prepare(shadow: dict) -> dict:
    """Generate blank forms without leaking machine scores or legacy opinions."""
    if shadow["version"] != "2.0":
        raise ValueError("Expected rubric 2.0")
    rows = []
    for run in shadow["runs"]:
        units = {key: dict.fromkeys(unit["items"]) for key, unit in _units(run)}
        rows.append(dict(source=run["source"], task_id=run["task_id"], run_id=run["run_id"],
                         archive=run["archive"], units=units, flags=None, acceptable=None,
                         signed_by="", evidence=""))
    return dict(version="2.0", split="calibration", rows=rows)


def compare(shadow: dict, gold: dict) -> dict:
    """Compare only human-labeled tasks, with abstentions outside score denominators."""
    if gold.get("version") != "2.0" or gold.get("split") != "calibration" or not gold.get("rows"):
        raise ValueError("Expected nonempty v2 calibration set")
    runs = {r["archive"]: r for r in shadow["runs"]}
    if len(runs) != len(shadow["runs"]):
        raise ValueError("Duplicate archive")
    dimensions = {}
    decisions = Counter()
    for row in gold["rows"]:
        run = runs.pop(row["archive"], None)
        if not run or any(row[k] != run[k] for k in ("task_id", "source", "run_id")):
            raise ValueError("Unknown, changed or duplicate review")
        if (not is_human_signature(row["signed_by"]) or not row["evidence"].strip()
                or type(row["acceptable"]) is not bool or not isinstance(row["flags"], list)
                or not set(row["flags"]) <= {"F1", "F2", "F3", "F4", "F5", "F6"}
                or (row["flags"] and row["acceptable"])):
            raise ValueError("Invalid human review")
        if set(row["units"]) != set(dict(_units(run))):
            raise ValueError("Incomplete unit coverage")
        for key, unit in _units(run):
            scores = row["units"][key]
            if set(scores) != set(unit["items"]):
                raise ValueError("Incomplete dimension coverage")
            for dim, item in unit["items"].items():
                expected = scores[dim]
                counts = dimensions.setdefault(dim, Counter())
                if expected in ("unverified", "conflicting", "not_applicable"):
                    counts["human_" + expected] += 1
                    continue
                gate = dim.startswith("A")
                if gate and type(expected) is not bool:
                    raise ValueError("Expected boolean gate")
                if not gate and (type(expected) is not int or not 1 <= expected <= 5):
                    raise ValueError("Expected 1–5 score")
                if gate and not expected and row["acceptable"]:
                    raise ValueError("Failed gate cannot be accepted")
                if item["state"] != "verified":
                    counts["abstained"] += 1
                else:
                    actual = item["passed" if gate else "score"]
                    counts["agree" if actual == expected else "disagree"] += 1
        predicted = run["quality"] == "quarantine"
        decisions["acceptable" if row["acceptable"] else "unacceptable"] += 1
        if row["acceptable"] and predicted:
            decisions["false_quarantine"] += 1
        if not row["acceptable"] and not predicted:
            decisions["missed_quarantine"] += 1
    rates = {}
    for dim, counts in dimensions.items():
        total = counts["agree"] + counts["disagree"]
        rates[dim] = counts["agree"] / total if total else None
    return dict(version="2.0", gold_fingerprint=fingerprint(gold), reviewed=len(gold["rows"]),
                agreement=rates,
                false_quarantine_rate=(decisions["false_quarantine"] / decisions["acceptable"]
                                       if decisions["acceptable"] else None),
                missed_quarantine_rate=(decisions["missed_quarantine"] / decisions["unacceptable"]
                                        if decisions["unacceptable"] else None),
                remaining=len(runs), decisions=dict(decisions),
                dimensions={d: dict(c) for d, c in dimensions.items()})


def write_review(audit: Path, output: Path, gold: Path | None = None) -> None:
    """Write a blind form or a comparison without replacing prior reviews."""
    shadow = json.loads(audit.read_text("utf-8"))["native"]["rubric_v2"]
    result = compare(shadow, json.loads(gold.read_text("utf-8"))) if gold else prepare(shadow)
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
