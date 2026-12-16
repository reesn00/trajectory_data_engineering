"""P1 branch and coverage summaries shared by the CLI and pipeline."""
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .dom import detect_block


@dataclass
class Summary:
    counts: Counter
    missing: Counter
    blocked: Counter
    filters: Counter
    legacy_recomputed: list[str]
    outcomes: list[Mapping[str, Any]]
    total_sites: int
    usable: int


def summarize(files: Sequence[Path], *, emit: Callable[[str], None] = print) -> Summary:
    counts: Counter = Counter()
    missing: Counter = Counter()
    blocked: Counter = Counter()
    filters: Counter = Counter()
    legacy_recomputed: list[str] = []
    outcomes: list[Mapping[str, Any]] = []
    total_sites = 0
    usable = 0
    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            emit(f"[skip] {f.name} 不是合法 JSON")
            continue
        total_sites += (data.get("ledger") or {}).get("total_sites", 0)
        counts.update((data.get("ledger") or {}).get("by_branch", {}))
        for b in (data.get("ledger") or {}).get("missing_branches", []):
            missing[b] += 1
        outcomes.extend(o for o in (data.get("outcomes") or []) if isinstance(o, Mapping))
        reason = str(data.get("search_blocked") or "")
        recomputed = False
        if "search_blocked" not in data:
            # 存量存档（该字段引入之前跑的）：从存档里的观察**确定性重算**。
            #
            # 不重算的话，这些存档会被算成「可跑」——而其中被验证码页拦下的
            # 恰恰是最不该被算作可跑的。与 provenance 那条同款：**缺字段 ≠ 空值**。
            # 判定用的是同一个 :func:`detect_block`，不是第二套逻辑。
            #
            # 正文取 ``body_text``（全文）优先、``body_preview`` 兜底：
            # 限流词（"访问过于频繁"）完全可能落在摘要之外，用摘要判会漏，
            # 而漏掉的结果是「被拦的存档被算成可跑」。``body_preview`` 分支
            # 服务的是摘要时代落的老存档——那些存档本来就只剩摘要可用。
            o = data.get("search_observation") or {}
            reason = detect_block(
                str(o.get("url") or ""), str(o.get("page_title") or ""),
                str(o.get("body_text") or o.get("body_preview") or ""),
            )
            recomputed = bool(reason)
        if reason:
            blocked[reason] += 1
            if recomputed:
                legacy_recomputed.append(f.name)
        else:
            usable += 1
        filters.update(data.get("candidate_filter") or {})

    return Summary(counts, missing, blocked, filters, legacy_recomputed, outcomes,
                   total_sites, usable)
