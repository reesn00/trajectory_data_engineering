"""Independent playback barrier annotations, kept separate from training eligibility."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

from trajectory_pipeline.evaluation.trajectory_eval import blind
from trajectory_pipeline.executor.branches import BRANCH_LABELS
from trajectory_pipeline.native_traces import check_credentials

REASONS = {
    "subscription_wall": "必须订阅或购买",
    "login_required": "必须先登录",
    "broken": "页面失效或内容损坏",
    "wrong_content": "非目标内容",
    "partial_free": "仅能试看",
    "trailer_only": "只有预告片",
    "blocked": "地区或访问限制",
    "not_play_site": "不是播放站点",
}


def historical_card(path: Path, index: int) -> dict:
    """Select one old site observation by its exact archive digest and visit index."""
    raw = path.read_bytes()
    run = json.loads(raw)
    if (type(index) is not int or not 0 <= index < len(run["visits"])
            or (run.get("provenance") or {}).get("fixture")):
        raise ValueError("Invalid historical visit")
    visit = run["visits"][index]
    obs = visit["site_obs"]
    if "hermes_trace" in visit or not obs or obs["url"] != visit["landed_url"]:
        raise ValueError("Expected an original legacy site observation")
    digest = hashlib.sha256(raw).hexdigest()
    observation = blind._observation(obs)
    evidence = dict(target=run["title"], host=urlsplit(obs["url"]).hostname,
                    initial=observation, last=observation, samples=[None, None],
                    prior_duration_s=None, source_changed=None)
    check_credentials(json.dumps(evidence, ensure_ascii=False))
    identity = dict(batch_id=run["batch_id"], task_id=run["task_id"], run_id=run["run_id"],
                    archive_sha256=digest, visit_index=index, evidence_sha256=blind._digest(evidence))
    return dict(id=blind._digest(identity), **identity, evidence=evidence)


INSTRUCTION = blind.INSTRUCTION.split("仅返回 JSON")[0] + (
    "判断本次匿名访问能否观看目标正片。明确付费要求、登录要求、页面失效或内容不符可判 failed。"
    "仅有会员宣传、导航栏登录或暂时加载不足以判定。failed 必须选择唯一 reason，其余情况填 none。"
    "可用原因：" + json.dumps(REASONS, ensure_ascii=False) +
    "。仅返回 JSON 对象，字段为 category、playback、reason、note，note 用一句中文说明依据。"
)


def _label(row):
    label = blind._label(row)
    reason = row.get("reason")
    if (reason not in (*REASONS, "none")
            or (label["playback"] == "failed") != (reason != "none")):
        raise ValueError("A negative label requires one explicit barrier")
    return dict(label, reason=reason)


def judge_card(card: dict, client: Any, model: str) -> dict:
    """Judge only archived observations without the real or historical branch."""
    return blind._judge(card, client, model, INSTRUCTION, _label)


def _cards(paths, historical):
    cards = blind.review_cards(paths) if paths else []
    cards.extend(historical_card(path, index) for path, index in historical)
    if not cards or len({c["id"] for c in cards}) != len(cards):
        raise ValueError("Empty or repeated review selection")
    return cards


def compare_reviews(paths: Sequence[Path], historical: Sequence[tuple[Path, int]],
                    human: dict, judges: Sequence[dict]) -> dict:
    """Compare the same blind inputs separately by collector generation."""
    cards = _cards(paths, historical)
    blind._human(cards, human, _label)
    answers = blind._index(judges, {c["id"] for c in cards})
    result = {}
    for source in ("hermes", "historical"):
        selected = [c for c in cards if ("trajectory_id" in c) == (source == "hermes")]
        if not selected:
            continue
        keys = {card["id"] for card in selected}
        subset = dict(human, rows=[row for row in human["rows"] if row["id"] in keys])
        report = blind._compare(selected, subset, [answers[k] for k in keys], INSTRUCTION,
                                _label, ("category", "playback", "reason"))
        report["scope"] = "blind_playback_barriers"
        negatives = [p for p in report["pairs"] if p["human"]["playback"] == "failed"]
        report["negative_reasons"] = {
            "n": len(negatives),
            "hits": sum(p["human"]["reason"] == p["judge"]["reason"] for p in negatives),
        }
        result[source] = report
    return result


def negative_gold(paths: Sequence[Path], historical: Sequence[tuple[Path, int]],
                  human: dict) -> dict:
    """Retain human negatives independently of judge predictions or pipeline acceptance."""
    cards = _cards(paths, historical)
    labels = blind._human(cards, human, _label)
    groups = {"hermes": [], "historical": [], "excluded": []}
    for card in cards:
        label = labels[card["id"]]
        if label["playback"] != "failed":
            groups["excluded"].append({"id": card["id"], "playback": label["playback"]})
            continue
        source = "hermes" if "trajectory_id" in card else "historical"
        groups[source].append({**{k: v for k, v in card.items() if k != "evidence"}, **label})
    return dict(scope="human_barrier_reference", source_kind="human", signed_by=human["signed_by"],
                reviewed_at=human["reviewed_at"], **groups)


def calibration_gold(paths: Sequence[Path], historical: Sequence[tuple[Path, int]],
                     human: dict) -> dict | None:
    """Create native calibration rows only for supported, trajectory-bound failure branches."""
    negatives = negative_gold(paths, historical, human)["hermes"]
    runs = {hashlib.sha256(raw).hexdigest(): json.loads(raw)
            for raw in (path.read_bytes() for path in paths)}
    rows = []
    for row in negatives:
        # Historical review cards lack a separate, bound derivative heading.
        if row["reason"] == "wrong_content" or row["reason"] not in BRANCH_LABELS:
            continue
        run = runs[row["archive_sha256"]]
        visit, = [v for v in run["visits"]
                  if (v.get("hermes_trace") or {}).get("trajectory_id") == row["trajectory_id"]]
        rows.append(dict(gold_id=row["id"], trajectory_id=row["trajectory_id"],
                         task_id=row["task_id"], url=visit["landed_url"], site_url=visit["url"],
                         branch=row["reason"], category=row["category"], source_kind="human",
                         signed_by=human["signed_by"], pool="negative", note=row["note"],
                         captured_at=run["provenance"]["captured_at"]))
    if not rows:
        return None
    data = dict(schema_version=1, split="calibration", gold_basis="historical",
                gold_version="barriers-" + blind._digest(human)[:16], rows=rows)
    if len(blind.parse_gold(data).usable_rows()) != len(rows):
        raise ValueError("Invalid negative calibration set")
    return data


def _current_label(row):
    state = row.get("player_state")
    access = row.get("access")
    note = row.get("note")
    if (row.get("category") not in blind.GOLD_CATEGORIES
            or state not in ("started", "unavailable", "unknown")
            or access not in (*REASONS, "full", "unknown")
            or (access in ("full", "partial_free") and state != "started")
            or not isinstance(note, str) or not note.strip()):
        raise ValueError("Invalid revisit verdict")
    return {key: row[key] for key in ("category", "player_state", "access", "note")}


def _revisit_labels(cards, human):
    return blind._human(cards, human, _current_label, basis="current")


def revisit_gold(paths: Sequence[Path], historical: Sequence[tuple[Path, int]],
                 human: dict) -> dict:
    """Record barriers to full viewing on revisit, independently of archived playback."""
    cards = _cards(paths, historical)
    labels = _revisit_labels(cards, human)
    groups = {"hermes": [], "historical": [], "excluded": []}
    for card in cards:
        label = labels[card["id"]]
        source = "hermes" if "trajectory_id" in card else "historical"
        if label["access"] not in REASONS:
            source = "excluded"
        groups[source].append({**{k: v for k, v in card.items() if k != "evidence"}, **label})
    return dict(scope="full_viewing_barriers", basis="current", source_kind="human",
                signed_by=human["signed_by"], reviewed_at=human["reviewed_at"], **groups)


def review_html(paths: Sequence[Path], historical: Sequence[tuple[Path, int]],
                human: dict | None = None) -> str:
    """Render an offline revisit form with optional previously confirmed responses."""
    cards = _cards(paths, historical)
    answers = _revisit_labels(cards, human) if human is not None else {}
    runs = {hashlib.sha256(raw).hexdigest(): json.loads(raw)
            for raw in (p.read_bytes() for p in [*paths, *(p for p, _ in historical)])}
    links = {}
    for card in cards:
        visits = runs[card["archive_sha256"]]["visits"]
        if "visit_index" in card:
            visit = visits[card["visit_index"]]
        else:
            visit, = [v for v in visits
                      if (v.get("hermes_trace") or {}).get("trajectory_id") == card["trajectory_id"]]
        url = visit["landed_url"]
        parsed = urlsplit(url)
        if (parsed.scheme not in ("https", "http") or parsed.username is not None
                or not parsed.hostname or parsed.hostname != card["evidence"]["host"]):
            raise ValueError("Unsafe or mismatched revisit link")
        links[card["id"]] = url
    data = json.dumps(dict(cards=cards, links=links, answers=answers), ensure_ascii=False)
    check_credentials(data)
    template = Path(__file__).with_name("negative_review.html").read_text(encoding="utf8")
    return template.replace("/*REVIEW_INPUT*/", data.replace("<", "\\u003c"))
