"""Resolve a control and its link target in an archived browser snapshot."""

import re


def observed_control(snapshot: str, ref: str) -> tuple[str, str] | None:
    lines = snapshot.splitlines()
    hits = [i for i, line in enumerate(lines) if re.search(rf"\[(?:ref=)?{ref}\]", line)]
    if len(hits) != 1:
        return None
    i, = hits
    # 动态计数器会改变整页快照。链接目的地址通常单独占下一行，也必须保持一致。
    href = lines[i + 1].strip() if i + 1 < len(lines) else ""
    line = lines[i].strip()
    if re.match(r"-?\s*link\b", line, re.I) and not href.startswith("- /url:"):
        return None
    return line, href if href.startswith("- /url:") else ""
