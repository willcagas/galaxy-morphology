"""Reconcile billing entries to known galaxy runs, independent of account balance."""
from datetime import datetime, timezone
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT / "runner"))
from screen import client, dump, read, save


def collect():
    c = client()
    runs = {}
    for path in ROOT.rglob("*launch.json"):
        record = read(path)
        if record.get("run_id"):
            runs[record["run_id"]] = str(path.relative_to(ROOT))
    if not runs:
        raise ValueError("No local galaxy receipts")
    costs = {}
    offset = 0
    while True:
        page = dump(c.billing.list_run_costs(limit=50, offset=offset, sort="launch_at", order="desc"))
        rows = page["items"]
        for item in rows:
            rid = item["run_id"]
            if rid in runs:
                costs[rid] = {"receipt":runs[rid], **item}
        offset += len(rows)
        if len(costs) == len(runs) or len(rows) < 50:
            break
    cents = sum(item["cents"] for item in costs.values())
    official_cents = sum(item["cents"] for item in costs.values() if item["receipt"].startswith("official-check/"))
    training_cents = sum(item["cents"] for rid,item in costs.items() if rid.startswith("trn_"))
    result = {"as_of_utc": datetime.now(timezone.utc).isoformat(), "posted_usd":cents/100,
              "official_comparison_posted_usd":official_cents/100, "training_runs_posted_usd":training_cents/100,
              "runs_in_ledger":len(costs), "receipts":len(runs), "missing_from_ledger":sorted(set(runs)-set(costs)),
              "items":costs}
    save(HERE / "run-state/galaxy-costs.json",result)
    print({key:val for key,val in result.items() if key!="items"})

if __name__=="__main__":
    collect()
