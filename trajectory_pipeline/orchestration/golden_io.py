"""Validated frozen rows and JSONL interchange shared by local and LS stages."""
import json

from trajectory_pipeline.evaluation.golden_ls import dataset

from . import transaction as tx


def rows(path):
    return [json.loads(line) for line in tx.checked(path).decode("utf-8-sig").splitlines() if line.strip()]


def lines(path, items):
    tx.publish(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
                             for r in items).encode())


def frozen(root, version, scope="site"):
    manifest = dataset.read_manifest(version, root=root)
    if manifest.get("version") != version:
        raise ValueError("Inconsistent version")
    load = dataset.load_trajectories if scope == "trajectory" else dataset.load_rows
    result = load(version, root=root)
    ids = {r["golden_id"] for r in result}
    if not result or not all(ids) or len(ids) != len(result):
        raise ValueError("Invalid frozen rows")
    return result
