"""Evidence-preserving review worksheets shared by preparation and publication."""
import json
from collections import Counter

from trajectory_pipeline.executor import review_queue as queue
from trajectory_pipeline.executor.archive import select_archives

from .ledger import digest
from .transaction import checked


def read(path):
    return json.loads(checked(path))


def review_rows(root):
    return [item.to_json() for path, _ in select_archives(root)
            for item in queue.extract_items(read(path))]


def _key(row):
    return row.get("landed_url") or row.get("url")


def verdicts(rows):
    decisions = {}
    for row in rows:
        choice = str(row.get("verdict") or "").strip()
        if not choice:
            continue
        actor = str(row.get("reviewed_by") or "").strip()
        if actor.lower().startswith("auto:"):
            continue
        if not actor or choice not in queue.VERDICTS:
            raise ValueError("裁定缺少人工来源或取值非法")
        decision = dict(verdict=choice, reviewed_by=actor, note=str(row.get("note") or ""))
        for key in {_key(row), row["url"]}:
            if not key or decisions.setdefault(key, decision)["verdict"] != choice:
                raise ValueError("裁定冲突")
    if not decisions:
        raise ValueError("没有人工裁定")
    return decisions


def worksheet(root, raw):
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    def immutable(row):
        return digest({k: v for k, v in row.items() if k not in ("verdict", "reviewed_by", "note")})

    expected = Counter(map(immutable, review_rows(root)))
    actual = Counter(map(immutable, rows))
    if expected != actual:
        raise ValueError("复核范围已变化")
    return rows
