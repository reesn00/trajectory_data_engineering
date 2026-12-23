import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
ledger = json.loads((root / "orchestration" / "run.json").read_text(encoding="utf-8"))
print("batch:", ledger["plan"]["batch_id"], "| scope:", ledger["plan"]["scope"],
      "| decision:", ledger.get("decision"))
for sid, row in ledger["stages"].items():
    reason = str(row.get("reason") or "")
    finding = str(row.get("findings") or "")
    print(f"  {sid:<16} {str(row.get('status')):<10} {reason[:70]} {finding[:60]}")

review = root / "orchestration" / "review.json"
if review.exists():
    print("\n--- orchestration/review.json (the real pending list) ---")
    print(json.dumps(json.loads(review.read_text(encoding="utf-8")), ensure_ascii=False, indent=1)[:1500])

for name in ("native_audit.json", "p1_report.json"):
    p = root / "orchestration" / name
    if p.exists():
        print(f"\n--- {name} ---")
        print(json.dumps(json.loads(p.read_text(encoding="utf-8")), ensure_ascii=False)[:1200])
