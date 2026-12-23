import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
d = json.loads(p.read_text(encoding="utf-8"))


def shape(v, depth=0, key=""):
    pad = "  " * depth
    if isinstance(v, dict):
        print(f"{pad}{key}: dict({len(v)}) keys={list(v)[:14]}")
        if depth < 1:
            for k, sub in list(v.items())[:20]:
                shape(sub, depth + 1, k)
    elif isinstance(v, list):
        print(f"{pad}{key}: list({len(v)})")
        if v and depth < 1:
            shape(v[0], depth + 1, f"{key}[0]")
    elif isinstance(v, str):
        print(f"{pad}{key}: str len={len(v)} :: {v[:110]!r}")
    else:
        print(f"{pad}{key}: {type(v).__name__} :: {str(v)[:80]}")


print("ROOT KEYS:", list(d))
for k, v in d.items():
    shape(v, 0, k)

for name in ("outcomes", "visits", "steps", "intermediates"):
    arr = d.get(name)
    if isinstance(arr, list):
        print(f"\n===== {name}: {len(arr)} items =====")
        for i, item in enumerate(arr):
            if isinstance(item, dict):
                brief = {kk: (str(vv)[:60] if not isinstance(vv, (dict, list)) else
                              f"<{type(vv).__name__} len={len(vv)}>")
                         for kk, vv in item.items()}
                print(f"  [{i}] {json.dumps(brief, ensure_ascii=False)[:300]}")
